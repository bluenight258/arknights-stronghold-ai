"""
===============================================================================
奈奈纯规则全接管单人 +20 脚本引擎（NanaFullRulePolicy · V8）
===============================================================================
设计铁律（100% 公平合规，独立于 stronghold_rl_ai 核心模拟器与其他第三方脚本）：
  1. 100% 纯确定性规则：零神经网络、零 ONNX/PyTorch、零随机采样。
  2. 100% 零作弊信息：仅读取游戏实机公开可见状态（回合/血量/资金/本数/升本刷店费/
     商店 6 卡/场上与整备区/装备背包/盟约人数与层数/Ban 表/候选策略/地图地形/下波公开预告）；
     绝不访问 env.current_spawns、env.rng、任何隐藏刷怪表，绝不调用战斗模拟或前瞻搜索。
  3. V5 综合体系（四本五精锐超频刷店 + 精确防劫持伊桑/银行 + 阵营核心引擎 + R14/R15 决战全变现）：
     - 精确判定 2->3 档高分劫持（仅拦 2 奥术买伊桑/真理，保留 90%+ 4 本 2g 定向伊桑抽卡）；
     - 坎诺特仅在 R1-R6 吃前期利息，进入 4 本/R7+ 立刻全面解锁资金全力 D 5 精锐；
     - R1-R12 坚守 4 本 5 精锐经济纪律，仅买 1g 神装/神器/精锐二合一；达到 5 精锐 6 核或 R13+
       火力全开购入 S 级 2-3g Boss 杀手神装与多功能补剂；
     - R14-R15 决战全员变现（卖出所有整备银行/挂件/非战力牌）梭哈最后精锐与顶级输出装；
     - 摆位阶段复用经 5090 严格盲测验证的 NanaPlacer (V4)。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# 确保可导入同级 stronghold_rl_ai 公开类型与常量（只读，不修改任何模拟器代码）
_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
for _cand_rl in (_WORKSPACE / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
    if _cand_rl.is_dir() and str(_cand_rl) not in sys.path:
        sys.path.insert(0, str(_cand_rl))
        break
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from combat_sim import BOARD_COLS  # noqa: E402
from env import (  # noqa: E402
    ACQUIRE_EQUIP_BY_OP,
    ACT_BUY_START,
    ACT_END_BALANCED,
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
    EQUIP_BAG_CAPACITY,
    MAX_EQUIPS_PER_UNIT,
    NON_ELITE_EQUIPS,
    SHOP_SLOTS,
    STRAT_META,
    TOTAL_ROUNDS,
    TRANSFORM_EQUIP_COVENANT,
    TWO_MERGE_ELITE_OPS,
    EquipInst,
    EquipmentSpec,
    OperatorSpec,
    ShopCard,
    StrongholdRLEnv,
    UnitInst,
)

try:
    from .placer import plan_wave_tiles_for_env  # noqa: E402
except ImportError:
    from placer import plan_wave_tiles_for_env  # type: ignore[no-redef]  # noqa: E402


# ── 10 核心阵营基础强度先验（鸽巢原理保证前 4 覆盖 97.6% 随机 5-Ban 局，前 6 覆盖 100%！） ──
FACTION_BASE_PRIOR: dict[str, float] = {
    "维多利亚": 165.0,  # S++ (79-90% R14 / 68-70% R15)：绝对王者，只要未 Ban 绝不动摇！
    "谢拉格": 128.0,    # S+  (52-57% R14 / 37-45% R15)：灵知+初雪+耶拉不融冰+哈洛德奶+雪山巨人
    "炎": 124.0,        # S+  (67-86% R14)：风絮群奶休整+12 + 拜松/余双坦 + T5 17 张炎池 + 6 炎元素爆发
    "叙拉古": 118.0,    # S   (配 band_amedic Touch +16 = 134 反超)：复奏刷店狂叠层 + 斥罪 + 忍冬 + 伺夜
    "乌萨斯": 92.0,     # A+  ：乌啾回血叠层 + 双T1核心 + 维伊/赫拉格/冻河/塔露拉
    "萨尔贡": 86.0,     # A   ：仅前 5 全 Ban 或专精时采用
    "莱塔尼亚": 80.0,
    "卡西米尔": 78.0,
    "伊比利亚": 74.0,
    "阿戈尔": 70.0,
}

# ── 开局策略基础评分（按 300 局开发集实测胜率与 4 本 5 精锐体系机理重校准） ──
STRAT_BASE_SCORE: dict[str, float] = {
    "band_ioleta": 50.0,     # 伊奥莱塔：29 高血 + 5 精锐=+50% 攻血，最契合 4 本 5 精锐！
    "band_amiya": 49.0,      # 阿米娅：4-5 激活盟约全员 +30%/+40% 攻血，攻防双拉满！
    "band_bonus": 45.0,      # 复奏：双倍三选一，4 本频繁合精锐收益爆炸
    "band_cannot": 44.0,     # 坎诺特：R1-R6 吃息 + R7+ 全力梭哈
    "band_weakness": 42.0,   # 陈：破高甲 Boss，但无血量加成，排在双攻血神策之后
    "band_amedic": 40.0,     # Touch：28 高血 + 不占人口 3 目标群奶（配无奶阵营 40+14+16=70）
    "band_smith": 38.0,      # 奥达：白送 5 件本级装（配维多利亚 38+14+4=56）
    "band_sarkazb": 32.0,    # 歌利亚：40 血超大容错
    "band_pith": 29.0,       # Pith：白送调和但占精锐格且 24 血，放中游
    "band_siracusa": 25.0,   # 裁度：26 血 + 首刷返 1 金
    "band_victoria": 22.0,   # 洛洛：维多利亚开放时 22+44=66 稳居第一优先级！
    "band_kjerag": 16.0,     # 休露丝：谢拉格开放时 16+28=44
    "band_sargon": 10.0,     # 娜仁图亚
    "band_mlynar": 6.0,      # 玛恩纳
    "band_lmlee": 0.0,       # 老鲤：R1-R2 零资金高危
    # 实机扩展策略
    "band_closeout": 36.0,
    "band_kjerag2": 32.0,
    "band_clementia": 22.0,
}

# 策略 -> (绑定核心阵营, 选策协同加分, 局内导向加分)
STRAT_FACTION_SYNERGY: dict[str, tuple[str, float, float]] = {
    "band_victoria": ("维多利亚", 44.0, 44.0),
    "band_smith": ("维多利亚", 14.0, 18.0),
    "band_kjerag": ("谢拉格", 28.0, 28.0),
    "band_kjerag2": ("谢拉格", 28.0, 28.0),
    "band_amedic": ("叙拉古", 16.0, 16.0),
    "band_siracusa": ("叙拉古", 14.0, 16.0),
    "band_closeout": ("炎", 24.0, 26.0),
    "band_sargon": ("萨尔贡", 16.0, 18.0),
    "band_mlynar": ("卡西米尔", 14.0, 16.0),
    "band_clementia": ("阿戈尔", 14.0, 16.0),
}

# ── 装备分类表 ──
BANNED_EQUIPS: frozenset[str] = frozenset({
    "投机骰子",      # 装备后会强行弹出换策略三选一卡死托管，严禁购买与穿戴
})

TOXIC_EQUIPS: frozenset[str] = frozenset({
    "虹彩活血饮料",  # no_heal=True 禁疗毒装
    "雪祀之衣",      # block -1
    "不屈弹射器",    # hp -30%
})

NOOP_SHOP_EQUIPS: frozenset[str] = frozenset({
    "紧急调度券",
    "定期存折",
    "一次性促销券",
    "信标",
    "博士投影",
    "投机骰子",
    "卫戍推荐信",
    "人事部记录",
})

UNUSABLE_BAG_EQUIPS: frozenset[str] = TOXIC_EQUIPS | NOOP_SHOP_EQUIPS | BANNED_EQUIPS

ONE_GOLD_VALUE_EQUIPS: frozenset[str] = frozenset({
    "源石溶剂",   # 1g +40% ATK!!
    "伪装服",     # 1g +24% ATK +18% HP!
    "蜂鸣器",     # 1g +40% HP!
    "突袭手雷",   # 1g +20% ATK +15% HP!
    "维式重锤",   # 1g +15% ATK
    "奥术法阵",   # 1g
})

S_TIER_PAID_EQUIPS: frozenset[str] = frozenset({
    "天马之枪",
    "天马之盔",
    "双模机械臂",
    "汲取者之心",
    "动能加速器",
    "不退者力场",
    "佣兵名牌",
    "终极维式重锤",
    "伊比利亚骨刺刀",
    "可靠怀表",
    "精准狙击镜",
    "叙拉古正装",
    "炎国短刀",
    "谢拉格不融冰",
    "乌萨斯呼吸器",
    "萨尔贡浓茶",
    "迅捷作战粮",
    "卡西米尔竞技旗",
    "莱塔尼亚小鼓",
    "驱逐者警棍",
    "动能单手弩",
    "驱逐者瓦斯",
    "M3茧甲",
    "护盾无人机",
})

TANK_PREFER_EQUIPS: frozenset[str] = frozenset({
    "不退者力场",
    "不退者卫护系统",
    "不退者之盾",
    "坚守盾牌",
    "歌利亚头盔",
    "蜂鸣器",
    "驱逐者防暴装备",
    "乌萨斯呼吸器",
    "天马之盔",
    "M3茧甲",
    "护盾无人机",
})

EQUIP_COMBAT_VALUE: dict[str, float] = {
    "天马之耀": 125.0,
    "天马之枪": 76.0,
    "天马之盔": 66.0,
    "双模机械臂": 78.0,
    "汲取者之镰": 78.0,
    "汲取者之心": 72.0,
    "动能加速器": 68.0,
    "不退者力场": 68.0,
    "佣兵名牌": 72.0,
    "终极维式重锤": 76.0,
    "伊比利亚骨刺刀": 64.0,
    "可靠怀表": 60.0,
    "精准狙击镜": 58.0,
    "源石溶剂": 58.0,
    "伪装服": 54.0,
    "蜂鸣器": 44.0,
    "突袭手雷": 48.0,
    "叙拉古正装": 56.0,
    "炎国短刀": 56.0,
    "谢拉格不融冰": 56.0,
    "萨尔贡浓茶": 52.0,
    "莱塔尼亚小鼓": 50.0,
    "卡西米尔竞技旗": 52.0,
    "乌萨斯呼吸器": 54.0,
    "迅捷作战粮": 52.0,
    "动能单手弩": 50.0,
    "驱逐者瓦斯": 54.0,
    "M3茧甲": 48.0,
    "护盾无人机": 48.0,
    "阿戈尔重刃": 44.0,
    "汲取者之喙": 42.0,
    "驱逐者警棍": 48.0,
    "瓶装烈性反应": 44.0,
    "多功能补剂": 58.0,
    "灵巧涡轮手套": 34.0,
    "聚合急救箱": 34.0,
    "不退者之盾": 36.0,
    "歌利亚头盔": 34.0,
    "坚守盾牌": 24.0,
    "维式重锤": 36.0,
    "奥术法阵": 30.0,
    "变形同构体": 28.0,
}

# 各阵营王牌核心（精准突出每阵营的胜负拐点卡！）
FACTION_VIP_OPS: dict[str, dict[str, float]] = {
    "维多利亚": {
        "烛煌": 40.0, "酒神": 38.0, "维娜·维多利亚": 36.0, "白铁": 36.0,
        "涤火杰西卡": 34.0, "水灯心": 32.0, "凯瑟琳": 32.0, "Miss.Christine": 30.0,
        "哈洛德": 30.0, "慕斯": 26.0, "号角": 28.0, "澄闪": 28.0, "风笛": 22.0,
        "推进之王": 16.0, "琴柳": 16.0, "傀影": 14.0,
    },
    "谢拉格": {
        "灵知": 48.0, "初雪": 46.0, "圣聆初雪": 44.0, "凛御银灰": 42.0, "锏": 44.0,
        "耶拉": 34.0, "极光": 30.0, "哈洛德": 30.0, "雪猎": 28.0, "角峰": 26.0, "银灰": 30.0,
    },
    "叙拉古": {
        "荒芜拉普兰德": 46.0, "铃兰": 42.0, "贝洛内": 38.0, "斥罪": 36.0,
        "复奏": 38.0, "忍冬": 34.0, "伺夜": 34.0, "安洁莉娜": 32.0,
        "拉普兰德": 30.0, "奥斯塔": 28.0, "予愿安洁莉娜": 28.0, "缄默德克萨斯": 24.0,
        "弑君者": 14.0,
    },
    "萨尔贡": {
        "真言": 44.0, "娜仁图亚": 42.0, "异客": 38.0, "鸿雪": 38.0, "佩佩": 36.0,
        "森蚺": 34.0, "莎草": 34.0, "卡涅利安": 32.0, "百炼嘉维尔": 30.0,
        "泡泡": 28.0, "艾丝黛尔": 28.0, "至简": 24.0,
    },
    "炎": {
        "夕": 42.0, "烛煌": 42.0, "风絮": 40.0, "余": 38.0, "黍": 38.0, "仇白": 34.0,
        "重岳": 32.0, "诗怀雅": 28.0, "拜松": 26.0, "截云": 26.0, "老鲤": 28.0,
        "斩业星熊": 26.0, "假日威龙陈": 26.0, "令": 24.0, "林": 24.0,
        "星熊": 22.0, "年": 22.0, "矩": 22.0,
    },
    "乌萨斯": {
        "乌啾": 46.0, "塔露拉": 46.0, "冻河": 42.0, "维伊": 38.0, "怒潮凛冬": 36.0,
        "赫拉格": 32.0, "奥尔佳": 30.0, "折桠": 30.0, "烈夏": 26.0, "真理": 24.0,
        "早露": 26.0, "电弧": 26.0, "国度": 22.0,
    },
    "阿戈尔": {
        "克莱门莎": 42.0, "乌尔比安": 40.0, "浊心斯卡蒂": 36.0, "歌蕾蒂娅": 36.0,
        "归溟幽灵鲨": 30.0, "水月": 28.0, "深巡": 26.0, "斯卡蒂": 24.0,
        "安哲拉": 24.0, "幽灵鲨": 24.0,
    },
    "莱塔尼亚": {
        "纯烬艾雅法拉": 42.0, "艾雅法拉": 40.0, "锏": 38.0, "黑键": 34.0,
        "车尔尼": 32.0, "薇薇安娜": 30.0, "卡涅利安": 28.0, "复奏": 28.0,
        "止颂": 26.0, "折光": 24.0, "地灵": 22.0,
    },
    "卡西米尔": {
        "耀骑士临光": 42.0, "玛恩纳": 40.0, "锏": 38.0, "远牙": 32.0,
        "瑕光": 30.0, "薇薇安娜": 28.0, "焰尾": 24.0, "历阵锐枪芬": 24.0, "砾": 22.0,
    },
    "伊比利亚": {
        "引星棘刺": 42.0, "棘刺": 38.0, "流明": 34.0, "瑰盐": 30.0,
        "蓝毒": 30.0, "温蒂": 26.0, "艾丽妮": 28.0, "海沫": 24.0,
        "旅骨": 22.0, "深靛": 22.0,
    },
}

UNIVERSAL_HEALERS: dict[str, float] = {
    "纯烬艾雅法拉": 44.0,
    "流明": 36.0,
    "瑰盐": 32.0,
    "风絮": 32.0,
    "乌啾": 30.0,
    "哈洛德": 28.0,
    "莎草": 28.0,
    "白面鸮": 28.0,
    "夜莺": 28.0,
    "闪灵": 24.0,
    "赫默": 20.0,
    "调香师": 20.0,
    "苏苏洛": 16.0,
    "芙蓉": 12.0,
    "安赛尔": 12.0,
}

GOLDEN_AUX_BOARD_OPS: frozenset[str] = frozenset({"卡达", "云迹", "星极"})
FORESIGHT_BENCH_OPS: frozenset[str] = frozenset({"渡桥", "空弦", "寒檀"})

NO_HEALER_FACTIONS: frozenset[str] = frozenset({"叙拉古", "阿戈尔", "卡西米尔"})
LOW_TANK_FACTIONS: frozenset[str] = frozenset({"伊比利亚"})
T5_HEAVY_FACTIONS: frozenset[str] = frozenset({"谢拉格", "乌萨斯", "炎"})

LOSSLESS_BANK_OPS: frozenset[str] = frozenset({"真理", "至简", "温蒂", "铸铁"})
GROWTH_BANK_OPS: frozenset[str] = frozenset({"海沫", "宴"})
TELEPORT_FLIP_OPS: frozenset[str] = frozenset({"波登可", "褐果"})
ACQUIRE_ECO_FLIP_OPS: frozenset[str] = frozenset({
    "奥斯塔", "诗怀雅", "乌有", "凯瑟琳", "耶拉", "车尔尼", "奥尔佳", "承曦格雷伊", "卡涅利安",
})


class NanaFullRulePolicy:
    """
    奈奈 100% 纯规则单人 +20 全接管决策引擎（V8）：
      - 4 本 5 精锐超频刷店 + 精确 2->3 档防劫持（保留海量伊桑定向抽卡）
      - 坎诺特 R1-R6 吃息 + R7+/4 本全解锁梭哈
      - R14-R15 决战整备全变现 + 多功能补剂/S 级神装收割
      - 摆位阶段复用经 5090 严格盲测验证的 NanaPlacer (V4)
    """

    def __init__(
        self,
        *,
        placement_variant: str = "fast",
        focus_faction: str | None = None,
    ) -> None:
        self.placement_variant = "default" if placement_variant == "default" else "fast"
        self.focus_faction = focus_faction
        self.last_reason: str = ""
        self._locked_faction: str | None = None
        self._last_round_seen: int = 0
        self._ethan_flips_this_round: int = 0
        self._stack_flips_this_round: int = 0
        self._last_flip_round: int = 0
        self._banked_in_round: dict[str, int] = {}
        self._wave_sig: tuple[int, int, int] = (-1, -1, -1)
        self._wave_plan: dict[int, tuple[int, int]] = {}

    def reset_episode_state(self) -> None:
        self._locked_faction = None
        self._last_round_seen = 0
        self._ethan_flips_this_round = 0
        self._stack_flips_this_round = 0
        self._last_flip_round = 0
        self._banked_in_round = {}
        self.last_reason = ""
        self._wave_sig = (-1, -1, -1)
        self._wave_plan = {}

    def _select_placement_tile(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        pending = list(getattr(env, "_pending_place_units", ()) or ())
        placed_now = list(getattr(env, "_placed_this_wave", ()) or ())
        idx = len(placed_now)
        if idx >= len(pending):
            valid = np.flatnonzero(mask)
            return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

        sig = (int(env.round_num), len(pending), id(env.map_data))
        if idx == 0 or sig != self._wave_sig:
            counts = env._covenant_counts()
            active_map = dict(env._active_covenants(counts))
            sell_vals: dict[str, int] = {}
            for bu in env.board:
                sell_vals[bu.spec.name] = max(sell_vals.get(bu.spec.name, 0), int(bu.sell_value()))
            pub_ctx = {
                "round_num": int(env.round_num),
                "hp": int(env.hp),
                "level": int(env.level),
                "strategy_id": str(env.strategy_id or ""),
                "active_map": active_map,
                "layers": {k: int(v) for k, v in env.layers.items() if v > 0},
                "sell_vals": sell_vals,
                "difficulty_mode": str(getattr(env, "difficulty_mode", "mode_single_20")),
            }
            self._wave_plan = plan_wave_tiles_for_env(
                map_data=env.map_data,
                units=pending,
                preview=env.current_preview,
                public_ctx=pub_ctx,
                variant=self.placement_variant,
                strict_tile_only=True,
                guard_enabled=not bool(getattr(env, "pure_outcome_reward", False)),
            )
            self._wave_sig = sig

        target_cell = self._wave_plan.get(idx)
        if target_cell is not None:
            col, row = target_cell
            act = ACT_PLACE_START + row * BOARD_COLS + col
            if 0 <= act < len(mask) and bool(mask[act]):
                return act

        valid = np.flatnonzero(mask)
        return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

    # =========================================================================
    # 公开主入口：select_action(env)
    # =========================================================================
    def select_action(self, env: StrongholdRLEnv) -> int:
        mask = env.action_mask()
        if not mask.any():
            self.last_reason = "无合法动作，结束回合"
            return ACT_END_BALANCED

        cur_r = int(env.round_num)
        if cur_r < self._last_round_seen or (cur_r == 1 and env.in_strategy_pick):
            self.reset_episode_state()
        if cur_r != self._last_flip_round:
            self._last_flip_round = cur_r
            self._ethan_flips_this_round = 0
            self._stack_flips_this_round = 0
        self._last_round_seen = cur_r

        if env.in_placement_phase:
            act = self._select_placement_tile(env, mask)
            self.last_reason = f"奈奈V4摆位->{act - ACT_PLACE_START}"
            return act

        if env.in_strategy_pick:
            return self._pick_opening_strategy(env, mask)

        target = self._resolve_target_faction(env)

        if env.in_promo_shop:
            return self._pick_promo_action(env, mask, target)

        return self._select_rest_action(env, mask, target)

    # =========================================================================
    # 模块 A：开局策略联合评估 + 动态目标阵营路由
    # =========================================================================
    def _open_core_factions(self, env: StrongholdRLEnv) -> list[str]:
        return [c for c in env.catalog.core_covenants if c not in env.banned_core]

    def _pick_opening_strategy(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        open_cores = self._open_core_factions(env)
        pinned = self.focus_faction or env.focus_faction
        if pinned and pinned not in open_cores:
            pinned = None

        best_act = ACT_PICK_STRAT_START
        best_score = -1e9
        best_sid = ""

        for i, sid in enumerate(env.strategy_candidates):
            act = ACT_PICK_STRAT_START + i
            if act >= len(mask) or not bool(mask[act]):
                continue
            sc = self._score_strategy_candidate(sid, open_cores, pinned)
            if sc > best_score:
                best_score = sc
                best_act = act
                best_sid = sid

        self.last_reason = f"开局选策 {best_sid}(score={best_score:.1f})"
        return best_act

    def _score_strategy_candidate(
        self,
        sid: str,
        open_cores: list[str],
        pinned: str | None,
    ) -> float:
        base = STRAT_BASE_SCORE.get(sid, 10.0)
        meta = STRAT_META.get(sid)
        bound_fac = meta[3] if meta else None

        if bound_fac and bound_fac not in open_cores:
            if sid == "band_siracusa":
                base = 20.0
            else:
                return -50.0 + base * 0.2

        candidate_factions = [pinned] if pinned else (open_cores or ["维多利亚"])
        best_joint = -1e9
        for fac in candidate_factions:
            f_val = FACTION_BASE_PRIOR.get(fac, 55.0)
            syn = 0.0
            syn_info = STRAT_FACTION_SYNERGY.get(sid)
            if syn_info is not None and syn_info[0] == fac:
                syn += syn_info[1]
            if sid == "band_weakness" and fac == "维多利亚":
                syn += 6.0
            elif sid == "band_ioleta" and fac in ("维多利亚", "谢拉格", "叙拉古", "萨尔贡", "炎", "乌萨斯"):
                syn += 6.0
            elif sid == "band_amiya" and fac in ("维多利亚", "谢拉格", "叙拉古", "萨尔贡", "炎", "乌萨斯"):
                syn += 5.0
            elif sid == "band_smith" and fac == "维多利亚":
                syn += 4.0
            elif sid == "band_amedic" and fac in NO_HEALER_FACTIONS:
                syn += 14.0
            elif bound_fac and bound_fac != fac:
                syn -= 8.0
            joint = f_val + base + syn
            if joint > best_joint:
                best_joint = joint
        return best_joint

    def _resolve_target_faction(self, env: StrongholdRLEnv) -> str:
        open_cores = self._open_core_factions(env)
        if not open_cores:
            return "维多利亚"

        pinned = self.focus_faction or env.focus_faction
        if pinned and pinned in open_cores:
            self._locked_faction = pinned
            return pinned

        # V6 铁血锁定：一旦首回合根据 Ban 表与开局策略定下最优阵营，整局坚定执行绝不 R1-R3 摇摆废金！
        if self._locked_faction in open_cores:
            return self._locked_faction

        all_u = env._all_units()
        distinct_by_fac: dict[str, set[str]] = {c: set() for c in open_cores}
        elites_by_fac: dict[str, int] = {c: 0 for c in open_cores}
        for u in all_u:
            for c in u.effective_covenants():
                if c in distinct_by_fac:
                    distinct_by_fac[c].add(u.spec.name)
                    if u.elite:
                        elites_by_fac[c] += 1

        syn_info = STRAT_FACTION_SYNERGY.get(env.strategy_id)
        best_fac = open_cores[0]
        best_sc = -1e9
        for fac in open_cores:
            sc = FACTION_BASE_PRIOR.get(fac, 55.0)
            if syn_info is not None and syn_info[0] == fac:
                sc += syn_info[2]
            if env.strategy_id == "band_amedic" and fac in NO_HEALER_FACTIONS:
                sc += 10.0
            if env.strategy_id in ("band_ioleta", "band_weakness", "band_bonus") and fac == "谢拉格":
                sc += 4.0  # 无专属策略时谢拉格在 R15 表现极强，与叙拉古看策略精准分流
            n_dist = len(distinct_by_fac[fac])
            n_el = elites_by_fac[fac]
            lay = env.layers.get(fac, 0)
            sc += n_dist * 10.0 + n_el * 20.0 + min(40.0, lay * 0.30)
            if sc > best_sc:
                best_sc = sc
                best_fac = fac

        self._locked_faction = best_fac
        return best_fac

    # =========================================================================
    # 通用状态分析辅助
    # =========================================================================
    @staticmethod
    def _rule_hits_cov(spec: OperatorSpec, target_covs: tuple[str, ...], cov: str) -> bool:
        if not target_covs or cov in target_covs:
            return True
        if "__CORES__" in target_covs:
            return True
        if ("__SELF__" in target_covs or "__SELF_ALL__" in target_covs) and cov in spec.all_covenants:
            return True
        return False

    @classmethod
    def _has_acquire_stack_for(cls, spec: OperatorSpec, cov: str) -> int:
        total = 0
        for rule in spec.n_stack_rules:
            trig, target_covs, amt = rule[0], rule[1], rule[2]
            if trig == "acquire" and cls._rule_hits_cov(spec, target_covs, cov):
                total += int(amt)
        return total

    @classmethod
    def _has_rest_or_combat_stack_for(cls, spec: OperatorSpec, cov: str) -> int:
        total = 0
        for rule in spec.n_stack_rules:
            trig, target_covs, amt = rule[0], rule[1], rule[2]
            if trig in ("rest", "combat", "refresh", "enter_rest") and cls._rule_hits_cov(spec, target_covs, cov):
                total += int(amt)
        return total

    def _roster_stats(self, env: StrongholdRLEnv, target: str) -> dict[str, Any]:
        all_u = env._all_units()
        board_counts = env._covenant_counts(env.board)
        all_counts = env._covenant_counts(all_u)
        active_board = dict(env._active_covenants(board_counts))
        active_all = dict(env._active_covenants(all_counts))

        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        non_elite_counts: dict[str, int] = {}
        for u in all_u:
            if not u.elite:
                non_elite_counts[u.spec.name] = non_elite_counts.get(u.spec.name, 0) + 1

        has_harmony = any("调和" in u.effective_covenants() for u in all_u)
        target_distinct_raw = len({u.spec.name for u in all_u if target in u.effective_covenants()})
        target_eff_count = target_distinct_raw + (1 if (has_harmony and target_distinct_raw >= 1) else 0)
        board_target_count = board_counts.get(target, 0) + (
            1 if (board_counts.get("调和", 0) >= 1 and board_counts.get(target, 0) >= 1) else 0
        )

        healers = [u for u in all_u if u.spec.is_healer]
        melee_tanks = [u for u in all_u if u.spec.is_melee and not u.spec.is_healer]
        hard_tanks = [u for u in melee_tanks if u.spec.profession == "重装" or u.spec.n_block >= 3]
        aa_units = [u for u in all_u if u.spec.anti_air and not u.spec.is_healer]
        elites_total = sum(1 for u in all_u if u.elite)
        board_elites = sum(1 for u in env.board if u.elite)

        has_touch = env.strategy_id == "band_amedic"
        need_healer = (not has_touch) and (len(healers) == 0)
        need_tank = (
            (len(melee_tanks) == 0 and env.round_num <= 5)
            or (target in LOW_TANK_FACTIONS and len(hard_tanks) == 0 and env.round_num >= 4)
        )
        need_aa = len(aa_units) < (3 if env.current_preview.has_flying else 2)

        all_equips: list[EquipInst] = list(env.equip_bag)
        for u in all_u:
            all_equips.extend(u.equips)
        non_elite_eq_names = {e.spec.name for e in all_equips if not e.elite}
        all_eq_names = {e.spec.name for e in all_equips}
        board_equips_total = sum(len(u.equips) for u in env.board)
        open_equip_slots = sum(max(0, MAX_EQUIPS_PER_UNIT - len(u.equips)) for u in env.board)
        has_damaztic = "变形同构体" in all_eq_names
        has_lone_on_board = any("独行" in u.effective_covenants() for u in env.board)
        inv_mult = env._current_investor_mult(all_counts)

        foresight_cnt = all_counts.get("远见", 0)
        miracle_cnt = all_counts.get("奇迹", 0)
        want_foresight_2 = (foresight_cnt == 1) and (env.round_num <= 11)
        want_miracle_2 = (miracle_cnt == 1) and (env.round_num <= 12)

        core_board_units = sum(
            1 for u in env.board
            if (target in u.effective_covenants()) or u.elite or u.spec.name in GOLDEN_AUX_BOARD_OPS or "调和" in u.effective_covenants()
        )
        vic_unequipped = sum(
            1 for u in env.board
            if "维多利亚" in u.effective_covenants() and len(u.equips) == 0
        )

        return {
            "all_u": all_u,
            "board_counts": board_counts,
            "all_counts": all_counts,
            "active_board": active_board,
            "active_all": active_all,
            "owned_names": owned_names,
            "elite_names": elite_names,
            "non_elite_counts": non_elite_counts,
            "has_harmony": has_harmony,
            "target_eff_count": target_eff_count,
            "board_target_count": board_target_count,
            "target_active_stage": active_all.get(target, 0),
            "has_touch": has_touch,
            "need_healer": need_healer,
            "healer_count": len(healers),
            "need_tank": need_tank,
            "melee_count": len(melee_tanks),
            "hard_tank_count": len(hard_tanks),
            "need_aa": need_aa,
            "elites_total": elites_total,
            "board_elites": board_elites,
            "non_elite_eq_names": non_elite_eq_names,
            "all_eq_names": all_eq_names,
            "board_equips_total": board_equips_total,
            "open_equip_slots": open_equip_slots,
            "has_damaztic": has_damaztic,
            "has_lone_on_board": has_lone_on_board,
            "inv_mult": inv_mult,
            "foresight_cnt": foresight_cnt,
            "miracle_cnt": miracle_cnt,
            "want_foresight_2": want_foresight_2,
            "want_miracle_2": want_miracle_2,
            "core_board_units": core_board_units,
            "vic_unequipped": vic_unequipped,
            "free_space": (len(env.board) < env.deploy_cap) or (len(env.bench) < BENCH_CAPACITY),
            "bench_free": max(0, BENCH_CAPACITY - len(env.bench)),
        }

    def _cannot_interest_mode(self, env: StrongholdRLEnv) -> int:
        """
        V5 坎诺特真·利息法则：
          - R1..R6（未达 4 本前）：守 5 金滚前期雪球（+1g/回合，进 4 本直接带 15+ 金启动！）
          - R7+ 或进入 4 本后：彻底解除 5 金封印！全力投入 4 本 5 精锐超频刷店，绝不再被 1 块钱利息绑手绑脚！
        """
        if env.strategy_id != "band_cannot" or env.hp <= 14 or env.round_num >= 7 or env.level >= 4:
            return 0
        return 1

    def _would_stage2_hijack_tool(self, env: StrongholdRLEnv, op: OperatorSpec, st: dict[str, Any]) -> bool:
        """
        精确防劫持判定（修正 V4 误杀 90% 伊桑的 bug！）：
          - env._auto_select_roster 仅在恰好触发「2 档盟约（+85 分，最典型是奥术 2->3！）」时
            才会把 -14 惩罚的伊桑强行拉上场；1 档 (+24) 在正常满编时根本抢不过高战力主力！
          - 银行卡（无 -14 惩罚）仅拦 2 档和 1 档奥术/核心点亮。
        """
        if len(env.board) < env.deploy_cap:
            return True
        if op.name in st["owned_names"]:
            return False
        for cov in op.all_covenants:
            th2 = env._covenant_stage2_threshold(cov)
            cur_b = st["board_counts"].get(cov, 0)
            cur_a = st["all_counts"].get(cov, 0)
            if th2 is not None and (cur_b + 1 == th2 or cur_a + 1 == th2):
                return True
            # 对无 -14 惩罚的普通银行卡（如真理/温蒂），额外避免点亮 1 档核心或奥术被拉上场
            if op.name != "伊桑":
                th = env.catalog.cov_threshold.get(cov, 3)
                if cur_b + 1 == th or cur_a + 1 == th:
                    return True
        return False

    def _can_ethan_flip_now(self, env: StrongholdRLEnv, target: str, st: dict[str, Any]) -> bool:
        if env.level < 2 or self._ethan_flips_this_round >= 4:
            return False
        if env.ethan_virtual_covenant() != target:
            return False
        if any(u.spec.name == "伊桑" for u in env.bench) or any(u.spec.name == "伊桑" for u in env.board):
            return False
        if st["non_elite_counts"].get("伊桑", 0) >= 2:
            return False
        if len(env.board) < env.deploy_cap:
            return False
        if len(env.bench) >= BENCH_CAPACITY - 1:
            return False
        ethan_spec = env.catalog.operators.get("伊桑")
        if ethan_spec is not None and self._would_stage2_hijack_tool(env, ethan_spec, st):
            return False
        return True

    def _can_cycle_stack_op_safely(self, env: StrongholdRLEnv, op: OperatorSpec, target: str, st: dict[str, Any]) -> bool:
        if self._stack_flips_this_round >= 6:
            return False
        if len(env.board) < env.deploy_cap or st["bench_free"] < 1:
            return False
        name = op.name
        is_target = target in op.core_covenants
        if is_target and name not in st["elite_names"]:
            return False
        if st["non_elite_counts"].get(name, 0) >= 1:
            return False
        if (not is_target) and self._would_stage2_hijack_tool(env, op, st):
            return False
        acq_l = self._has_acquire_stack_for(op, target)
        if acq_l >= 3 and st["target_active_stage"] >= 1:
            return True
        if acq_l >= 2 and op.tier == 1 and st["target_active_stage"] >= 1:
            return True
        if name in ("凯瑟琳", "耶拉", "车尔尼", "奥尔佳") and target in op.core_covenants:
            return True
        if name == "奥斯塔":
            return True
        if name in ("诗怀雅", "乌有") and (st["inv_mult"] >= 2 or (target == "炎" and st["target_active_stage"] >= 1)):
            return True
        return False

    # =========================================================================
    # 模块 B：晋升 0 金三选一挑选
    # =========================================================================
    def _pick_promo_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
    ) -> int:
        st = self._roster_stats(env, target)
        best_act = -1
        best_sc = -1e9
        best_name = ""

        for s in range(min(SHOP_SLOTS, len(env.shop))):
            act = ACT_BUY_START + s
            if act >= len(mask) or not bool(mask[act]):
                continue
            card = env.shop[s]
            if card.bought or not card.name:
                continue
            sc = self._score_shop_card(env, card, target, st, is_promo=True)
            if sc > best_sc:
                best_sc = sc
                best_act = act
                best_name = card.name

        if best_act >= 0:
            self.last_reason = f"晋升三选一拿「{best_name}」(score={best_sc:.1f})"
            return best_act

        sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=True, urgent=True)
        if sell_act is not None:
            u = env.bench[sell_act - ACT_SELL_START]
            self.last_reason = f"晋升弹窗满编，售出「{u.spec.name}」腾格"
            return sell_act

        valid = np.flatnonzero(mask)
        return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

    # =========================================================================
    # 模块 C：商店卡片综合价值评估
    # =========================================================================
    def _score_shop_card(
        self,
        env: StrongholdRLEnv,
        card: ShopCard,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        if card.bought or not card.name:
            return -999.0
        eff_price = 0 if is_promo else int(env._effective_card_price(card))

        if card.kind == "equipment" and card.eq_spec is not None:
            return self._score_equipment_card(env, card.eq_spec, eff_price, target, st, is_promo=is_promo)
        if card.kind == "operator" and card.op_spec is not None:
            return self._score_operator_card(env, card.op_spec, eff_price, target, st, is_promo=is_promo)
        return -999.0

    def _score_equipment_card(
        self,
        env: StrongholdRLEnv,
        eq: EquipmentSpec,
        eff_price: int,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        name = eq.name
        if name in BANNED_EQUIPS:
            return -999.0
        if name in TOXIC_EQUIPS or eq.n_no_heal or eq.n_block < 0 or eq.n_hp < 0:
            return -200.0
        if name in NOOP_SHOP_EQUIPS:
            return -100.0
        if eq.is_coin:
            return 45.0 if eff_price == 0 else -10.0

        # ── 1. 顶级即时消耗品与神器 ──
        if name == "人事部文档":
            return 255.0 if env.deploy_cap < 9 else -50.0
        if name == "见钱眼开玩偶":
            if env.round_num >= TOTAL_ROUNDS:
                return -30.0
            return 145.0 if eff_price <= 1 else (55.0 if eff_price == 2 else -10.0)
        if name == "精打细算玩偶":
            rem_rounds = TOTAL_ROUNDS - env.round_num
            if rem_rounds >= 5:
                return 96.0 + (rem_rounds - 5) * 4.0
            if rem_rounds >= 3:
                return 32.0
            return -20.0
        if name == "驮兽储蓄罐":
            return 30.0 if eff_price <= 3 else -20.0
        if name == "拟态物质":
            best_pair_t = 0
            best_pair_core = False
            for u in st["all_u"]:
                if (not u.elite) and st["non_elite_counts"].get(u.spec.name, 0) >= 2:
                    is_c = target in u.effective_covenants()
                    if (is_c and not best_pair_core) or (is_c == best_pair_core and u.spec.tier > best_pair_t):
                        best_pair_t = u.spec.tier
                        best_pair_core = is_c
            if best_pair_t >= 3 and best_pair_core:
                return 175.0
            if best_pair_core or best_pair_t >= 3:
                return 140.0
            if best_pair_t >= 1:
                return 96.0
            return 15.0 if env.round_num >= 12 else -15.0
        if name in ("寻呼模块", "简易通讯机"):
            if st["target_eff_count"] < 6 and st["target_eff_count"] >= 1:
                return 74.0 if name == "寻呼模块" else 58.0
            if st["board_elites"] < 5 and st["target_eff_count"] >= 3:
                return 54.0 if name == "寻呼模块" else 44.0
            return 18.0
        if eq.is_id_card:
            return 36.0 if st["target_active_stage"] >= 1 else 10.0
        if name == "多功能补剂":
            if env.round_num >= 13 and st["target_active_stage"] >= 1:
                return 108.0
            if env.round_num >= 12 and st["target_active_stage"] >= 1:
                return 60.0
            return 2.0

        # ── 2. 天马之耀组合神器 ──
        if name == "天马之盔" and "天马之枪" in st["all_eq_names"]:
            return 220.0
        if name == "天马之枪" and "天马之盔" in st["all_eq_names"]:
            return 230.0

        # ── 3. V5 严格精锐优先装备纪律（坚守 V3 R1-R12 省钱合 5 精锐，5 精锐 6 核或 R13+ 火力全开武装！）──
        base_val = EQUIP_COMBAT_VALUE.get(name, 22.0 + 5.0 * eq.tier)
        can_merge_elite = (name not in NON_ELITE_EQUIPS) and (name in st["non_elite_eq_names"])

        trans_cov = TRANSFORM_EQUIP_COVENANT.get(name)
        if name == "变形同构体":
            has_target_partner = any(TRANSFORM_EQUIP_COVENANT.get(en) == target for en in st["all_eq_names"])
            if has_target_partner and st["target_eff_count"] == 5:
                base_val += 95.0
            else:
                base_val = 2.0
        elif trans_cov == target and st["has_damaztic"] and st["target_eff_count"] < 6:
            base_val += 85.0

        if can_merge_elite:
            base_val += 36.0 if env.round_num >= 8 else 16.0
        elif st["open_equip_slots"] <= 0:
            base_val -= 65.0

        is_vic = (target == "维多利亚")
        # 严格坚守 5 精锐 6 核纪律（绝不在未满 5 精锐前分流金币买贵装备），满 5 精锐 6 核或 R13+ 火力全开！
        ready_for_luxury_eq = (
            env.round_num >= 13
            or (st["board_elites"] >= 5 and st["target_eff_count"] >= 6)
        )

        if eff_price <= 1 and name in ONE_GOLD_VALUE_EQUIPS:
            if is_vic and (st["vic_unequipped"] > 0 or can_merge_elite):
                base_val += 24.0
            elif env.round_num <= 3:
                base_val -= 10.0
            elif env.round_num >= 5:
                base_val += 10.0
        elif eff_price >= 2:
            if not ready_for_luxury_eq and not can_merge_elite:
                if name in ("双模机械臂", "佣兵名牌", "终极维式重锤", "天马之枪", "汲取者之心") and env.round_num >= 11:
                    base_val -= 12.0
                else:
                    base_val -= 36.0
            else:
                # 已 5 精锐 6 核或进入 R13-R15 决战 -> 火力全开买顶级神装融化 Boss！
                if name in S_TIER_PAID_EQUIPS:
                    base_val += 22.0
                if target == "谢拉格" and name in ("谢拉格不融冰", "驱逐者警棍", "可靠怀表", "双模机械臂"):
                    base_val += 18.0
                elif target == "叙拉古" and name in ("叙拉古正装", "驱逐者警棍", "可靠怀表", "双模机械臂", "伊比利亚骨刺刀"):
                    base_val += 18.0
                elif target == "炎" and name in ("炎国短刀", "瓶装烈性反应", "可靠怀表", "双模机械臂"):
                    base_val += 18.0
                elif target == "乌萨斯" and name in ("乌萨斯呼吸器", "双模机械臂", "不退者力场"):
                    base_val += 18.0
                elif target == "萨尔贡" and name in ("萨尔贡浓茶", "可靠怀表", "迅捷作战粮", "双模机械臂"):
                    base_val += 20.0
                elif is_vic:
                    base_val += 14.0

        if is_promo:
            return base_val
        price_w = 5.2 if ready_for_luxury_eq else 7.0
        return base_val - eff_price * price_w

    def _score_operator_card(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        eff_price: int,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        name = op.name
        is_target = target in op.core_covenants
        is_harmony = "调和" in op.all_covenants
        is_already_elite = name in st["elite_names"]
        non_el_cnt = st["non_elite_counts"].get(name, 0)
        need_m = 1 if name in TWO_MERGE_ELITE_OPS else 2
        will_merge = non_el_cnt >= need_m
        is_pair = (not will_merge) and (non_el_cnt == 1) and (not is_already_elite)
        is_new_name = name not in st["owned_names"]

        score = 0.0

        # ── 1. 魔王（T6 调和神卡）──
        if is_harmony:
            if name == "魔王":
                if will_merge:
                    return 245.0
                score += 160.0 if (is_new_name and st["target_eff_count"] < 6) else 118.0
            else:
                score += 95.0 if (is_new_name and st["target_eff_count"] < 6) else 38.0

        # ── 2. 直接合精锐（三合一 / 2 合 1 星极）──
        if will_merge:
            promo_bonus = 36.0 + 10.0 * env.level
            if env.strategy_id == "band_bonus":
                promo_bonus *= 1.45
            jueji_bonus = 38.0 if (st["board_elites"] < 5 and not is_already_elite) else 4.0
            if is_target:
                score += 148.0 + 12.0 * op.tier + promo_bonus + jueji_bonus
                if is_already_elite and op.tier <= 2:
                    score -= 68.0
            elif name == "卡达":
                score += 136.0 + promo_bonus + jueji_bonus
            elif name in TWO_MERGE_ELITE_OPS:
                score += 122.0 + promo_bonus + jueji_bonus
            elif name == "云迹":
                score += 110.0 + promo_bonus + jueji_bonus
            elif op.is_healer and st["healer_count"] <= 1 and not st["has_touch"]:
                score += 118.0 + promo_bonus + jueji_bonus
            elif op.tier >= 4:
                score += 105.0 + 8.0 * op.tier + promo_bonus + jueji_bonus * 0.8
            else:
                score += (76.0 + promo_bonus + jueji_bonus * 0.5) if (env.round_num <= 10 or st["board_elites"] < 5) else 24.0
            acq_l = self._has_acquire_stack_for(op, target)
            if acq_l > 0 and st["target_active_stage"] >= 1:
                score += acq_l * 5.0 * st["inv_mult"]
            if name in ACQUIRE_EQUIP_BY_OP:
                score += 34.0
            return score if is_promo else (score - eff_price * 4.0)

        # ── 3. 目标主阵营干员 ──
        if is_target:
            vip = FACTION_VIP_OPS.get(target, {}).get(name, 14.0 + op.tier * 3.5)
            if is_new_name:
                if st["target_eff_count"] < 3:
                    score += 106.0 + vip
                elif st["target_eff_count"] < 6:
                    step_bonus = 122.0 if st["target_eff_count"] == 5 else (106.0 if st["target_eff_count"] == 4 else 92.0)
                    score += step_bonus + vip
                else:
                    if vip >= 38.0 or op.tier >= 5:
                        score += 88.0 + vip
                    elif op.tier == 4 or vip >= 32.0:
                        score += 62.0 + vip
                    elif op.is_healer and st["need_healer"]:
                        score += 88.0 + vip
                    else:
                        score += 22.0 + vip * 0.5
            else:
                if not is_already_elite:
                    pair_base = 84.0 + 9.0 * op.tier + vip * 0.65
                    if st["board_elites"] < 5:
                        pair_base += 18.0
                    score += pair_base
                else:
                    # 已有该干员精锐：<获得时>叠层 / 凯瑟琳重锤 / 耶拉不融冰 / 奥斯塔刷新 高效循环！
                    if self._can_cycle_stack_op_safely(env, op, target, st):
                        acq_l = self._has_acquire_stack_for(op, target)
                        cyc = 38.0 + acq_l * 7.5 * st["inv_mult"]
                        if name == "凯瑟琳" and target == "维多利亚":
                            cyc += 44.0 * st["inv_mult"]  # 2g 净成本换 1 件维式重锤，神级！
                        elif name == "耶拉" and target == "谢拉格":
                            cyc += 42.0 * st["inv_mult"]  # 2g 净成本换 1 件谢拉格不融冰！
                        elif name in ("车尔尼", "奥尔佳"):
                            cyc += 36.0 * st["inv_mult"]
                        if name == "奥斯塔":
                            cyc += 40.0 * st["inv_mult"]
                        if name == "诗怀雅":
                            cyc += 30.0 * st["inv_mult"]
                        score += cyc
                    else:
                        score += 0.0

            acq_l = self._has_acquire_stack_for(op, target)
            if acq_l > 0 and (st["target_active_stage"] >= 1 or st["target_eff_count"] >= 2) and not is_already_elite:
                score += acq_l * 5.0 * st["inv_mult"]
            if not is_already_elite:
                rc_l = self._has_rest_or_combat_stack_for(op, target)
                if rc_l > 0:
                    score += min(38.0, rc_l * 2.1)

            if name in ("凯瑟琳", "耶拉", "车尔尼", "奥尔佳") and not is_already_elite:
                score += 30.0 * st["inv_mult"]
            if name == "奥斯塔" and not is_already_elite:
                score += 26.0 * st["inv_mult"]
            if name in ("白铁", "酒神", "铃兰", "灵知", "初雪", "圣聆初雪", "荒芜拉普兰德", "复奏", "风絮", "夕", "乌啾") and not is_already_elite:
                score += 26.0
        else:
            # ── 4. 非主阵营干员：黄金副羁绊 + 精准功能外援 + 精确防劫持伊桑 ──
            if name == "卡达" and not is_already_elite:
                if is_pair:
                    score += 84.0 if st["board_elites"] < 5 else 38.0
                elif is_new_name and env.round_num <= 11:
                    synergy_kada = (
                        target in ("维多利亚", "叙拉古", "乌萨斯", "炎", "萨尔贡", "谢拉格", "伊比利亚")
                        or st["board_counts"].get("奥术", 0) >= 1
                        or st["board_counts"].get("灵巧", 0) >= 1
                    )
                    score += 64.0 if synergy_kada else 42.0

            if name in TWO_MERGE_ELITE_OPS and not is_already_elite and env.round_num <= 12 and env.level >= 2:
                score += 68.0 + env.level * 5.0

            if name == "云迹" and not is_already_elite and env.round_num <= 12:
                if st["want_miracle_2"] or target in ("维多利亚", "叙拉古", "谢拉格"):
                    score += 56.0 if is_pair else 46.0

            if name in FORESIGHT_BENCH_OPS and st["want_foresight_2"] and is_new_name and st["bench_free"] >= 2:
                if not self._would_stage2_hijack_tool(env, op, st):
                    score += 48.0 if name == "渡桥" else 40.0

            if op.is_healer and not st["has_touch"]:
                if st["need_healer"]:
                    h_val = UNIVERSAL_HEALERS.get(name, 14.0 + op.tier * 3.0)
                    score += (76.0 if env.round_num >= 3 else 42.0) + h_val
                elif st["healer_count"] == 1 and is_pair and env.round_num >= 5:
                    score += 68.0 + op.tier * 5.0

            if op.is_melee and not op.is_healer and st["need_tank"]:
                if op.profession == "重装" or op.n_block >= 3:
                    score += 54.0 + op.tier * 4.0
                elif env.round_num <= 3:
                    score += 34.0

            # 维多利亚配全力熔铸(band_smith)前期白送 5 装：严控 R1-R3 杂牌数量(<=2)，绝不让杂牌吃光免费装焊死场上挤掉 6 维多利亚！
            max_early_fill = 2 if (target == "维多利亚" and env.strategy_id == "band_smith") else 4
            if env.round_num <= 3 and len(env.board) < min(max_early_fill, env.deploy_cap) and name not in (
                LOSSLESS_BANK_OPS | TELEPORT_FLIP_OPS | {"伊桑"}
            ):
                if not (op.profession == "重装" and st["melee_count"] >= 2):
                    score = max(
                        score,
                        38.0 + (10.0 if op.anti_air else 0.0) + (8.0 if op.n_block >= 2 else 0.0) + (8.0 if eff_price <= 2 else 0.0),
                    )

            # 精确防劫持伊桑定向抽本家核心（4 本 2g 抽本家核心的核武器！）
            if name == "伊桑" and self._can_ethan_flip_now(env, target, st):
                if is_promo:
                    score += 44.0 + env.level * 5.0
                else:
                    ethan_v = 60.0 + env.level * 7.0
                    if st["target_eff_count"] < 6 or st["board_elites"] < 5:
                        ethan_v += 18.0
                    score = max(score, ethan_v)

            if self._can_cycle_stack_op_safely(env, op, target, st):
                if name in ("诗怀雅", "乌有") and st["inv_mult"] >= 2:
                    score = max(score, 54.0)
                elif name == "奥斯塔":
                    score = max(score, 42.0 * st["inv_mult"])
                elif name in ("凯瑟琳", "承曦格雷伊") and target == "维多利亚" and st["open_equip_slots"] >= 2:
                    score = max(score, 48.0)

            if name == "缪尔赛思" and st["target_eff_count"] == 5 and any(
                TRANSFORM_EQUIP_COVENANT.get(en) == target for en in st["all_eq_names"]
            ):
                score = max(score, 88.0)

            if is_promo:
                score += op.tier * 9.0 + op.normal_power * 0.25
                if op.is_healer and st["need_healer"]:
                    score += 26.0
                if is_pair:
                    score += 28.0
            elif len(env.board) < env.deploy_cap and op.tier >= 5 and is_new_name:
                score = max(score, 32.0 + op.tier * 4.0)

            if "独行" in op.all_covenants and st["has_lone_on_board"] and is_new_name:
                score -= 58.0

        if is_promo:
            return score

        if eff_price == 0:
            return score + 42.0
        return score - eff_price * 5.5

    # =========================================================================
    # 模块 D：休整阶段主决策流水线
    # =========================================================================
    def _select_rest_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
    ) -> int:
        st = self._roster_stats(env, target)
        cannot_mode = self._cannot_interest_mode(env)

        if env.steps_this_round >= 41:
            eq_act = self._pick_equip_action(env, mask, target, st, force=True)
            if eq_act is not None:
                return eq_act
            self.last_reason = "步数接近上限，结束休整"
            return ACT_END_BALANCED

        # ── Step 1: 最高优先即时清算（跨回合银行变现 + 伊桑抽本家 + 吉星 + 波登可 + 叠层循环回收 + R14-15决战清挂件）──
        instant_sell = self._find_instant_flip_sell(env, mask, target, st)
        if instant_sell is not None:
            return instant_sell

        # ── Step 2: 0 金免费升本 & 销毁背包毒装 & 防爆背包穿装 ──
        if env.level < 6 and env.upgrade_cost == 0 and bool(mask[ACT_UPGRADE]):
            self.last_reason = f"0 金免费升至 {env.level + 1} 本"
            return ACT_UPGRADE

        toxic_sell = self._maybe_sell_toxic_equip(env, mask)
        if toxic_sell is not None:
            return toxic_sell

        if len(env.equip_bag) >= EQUIP_BAG_CAPACITY - 1:
            eq_act = self._pick_equip_action(env, mask, target, st, force=True)
            if eq_act is not None:
                return eq_act

        # ── Step 3: 扫描商店所有未购卡片并排序 ──
        scored_cards: list[tuple[float, int, ShopCard, int, bool]] = []
        for s in range(min(SHOP_SLOTS, len(env.shop))):
            card = env.shop[s]
            if card.bought or not card.name:
                continue
            eff_p = int(env._effective_card_price(card))
            sc = self._score_shop_card(env, card, target, st, is_promo=False)
            can_buy_now = bool(mask[ACT_BUY_START + s])
            scored_cards.append((sc, s, card, eff_p, can_buy_now))
        scored_cards.sort(key=lambda x: (x[0], -x[3], -x[1]), reverse=True)

        # ── Step 4: 「先升本再合三连」（L1->L4 快速冲 4 本拿 T5 晋升！）──
        if (
            env.level < 4
            and env.round_num <= 12
            and env.upgrade_cost <= 7
            and bool(mask[ACT_UPGRADE])
            and (cannot_mode == 0 or (env.money - env.upgrade_cost) >= 5 or env.upgrade_cost <= 3)
        ):
            for sc, s, card, eff_p, _can_buy in scored_cards:
                if sc < 70.0 or card.kind != "operator" or card.op_spec is None:
                    continue
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if st["non_elite_counts"].get(card.name, 0) >= need_m:
                    if env.money - env.upgrade_cost >= eff_p:
                        self.last_reason = f"先升 {env.level + 1} 本再合「{card.name}」拿更高阶晋升"
                        return ACT_UPGRADE

        # ── Step 5: 准点抢升 L1->L4 开满 6 格商店 ──
        early_upg = self._maybe_upgrade_level(env, mask, target, st, scored_cards, cannot_mode, early_priority=True)
        if early_upg is not None:
            return early_upg

        # ── Step 6: 必买 S 级超高优先卡 ──
        for sc, s, card, eff_p, can_buy_now in scored_cards:
            if sc < 54.0:
                break
            if can_buy_now:
                if cannot_mode >= 1 and (env.money - eff_p) < 5 and sc < 105.0:
                    continue
                self.last_reason = f"高优购入「{card.name}」(score={sc:.1f}, {eff_p}g)"
                return ACT_BUY_START + s
            if env.money >= eff_p and card.kind == "operator" and not st["free_space"]:
                sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=True, urgent=(sc >= 95.0))
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"卖「{u.spec.name}」腾格以购入高优「{card.name}」"
                    return sell_act
            deficit = eff_p - env.money
            if 0 < deficit <= 6 and sc >= 70.0 and (cannot_mode == 0 or sc >= 115.0):
                liquid = self._liquid_bench_gold(env, mask, target, st, urgent=(sc >= 115.0))
                if liquid >= deficit:
                    sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=(sc >= 115.0))
                    if sell_act is not None:
                        u = env.bench[sell_act - ACT_SELL_START]
                        self.last_reason = f"变现「{u.spec.name}」(+{u.sell_value()}g) 凑钱买「{card.name}」"
                        return sell_act

        # ── Step 7: 常规升本（L5/L6 收割 T5/T6 或补升）──
        upg_act = self._maybe_upgrade_level(env, mask, target, st, scored_cards, cannot_mode, early_priority=False)
        if upg_act is not None:
            return upg_act

        # ── Step 8: 常规正收益购入 ──
        buy_threshold = 24.0 if env.round_num <= 10 else 16.0
        for sc, s, card, eff_p, can_buy_now in scored_cards:
            if sc < buy_threshold:
                break
            if can_buy_now:
                if cannot_mode >= 1 and (env.money - eff_p) < 5 and sc < 72.0:
                    continue
                if card.kind == "operator" and card.name == "伊桑":
                    self.last_reason = f"买入「伊桑」准备即卖抽【{target}】({eff_p}g)"
                else:
                    self.last_reason = f"购入「{card.name}」(score={sc:.1f}, {eff_p}g)"
                return ACT_BUY_START + s
            if env.money >= eff_p and card.kind == "operator" and not st["free_space"] and sc >= 36.0:
                sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=False, urgent=False)
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"卖「{u.spec.name}」腾格买「{card.name}」"
                    return sell_act

        # ── Step 9: 主动清理整备区废卡 -> 回笼金币用于 4 本超频刷店（R14-R15 决战清空一切非对子挂件！）──
        if env.round_num >= 5 and len(env.board) >= env.deploy_cap:
            prune_min = 1 if env.round_num >= 14 else 3
            if len(env.bench) >= prune_min:
                prune_act = self._find_expendable_bench_sell(
                    env, mask, target, st, allow_bank=(env.round_num >= 14), urgent=False
                )
                if prune_act is not None:
                    u = env.bench[prune_act - ACT_SELL_START]
                    self.last_reason = f"变现整备卡「{u.spec.name}」(+{u.sell_value()}g) 支援刷店"
                    return prune_act

        # ── Step 10: 免费刷新白嫖 ──
        if env.free_refreshes > 0 and bool(mask[ACT_REFRESH]):
            if not (env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st)):
                self.last_reason = f"使用免费刷新（余 {env.free_refreshes} 次）"
                return ACT_REFRESH

        # ── Step 11: 高频付费搜牌 ──
        ref_act = self._maybe_paid_refresh(env, mask, target, st, scored_cards, cannot_mode)
        if ref_act is not None:
            return ref_act

        # ── Step 12: 战前穿戴背包所有有效装备 ──
        eq_act = self._pick_equip_action(env, mask, target, st, force=True)
        if eq_act is not None:
            return eq_act

        # ── Step 13: 「零废金」极致尾款利用（非坎诺特前期守息期）──
        if cannot_mode == 0 and env.money > 0:
            rescue_act = self._rescue_leftover_gold(env, mask, target, st, scored_cards)
            if rescue_act is not None:
                return rescue_act

        # ── Step 14: 回合结束前精准冻结买不起的超核心卡 ──
        if (
            env.round_num < TOTAL_ROUNDS
            and (not env.frozen)
            and bool(mask[ACT_FREEZE])
            and self._has_high_value_unaffordable_card(env, scored_cards, target, st)
        ):
            self.last_reason = "冻结商店保留买不起的核心卡至下回合"
            return ACT_FREEZE

        self.last_reason = f"休整完毕(R{env.round_num} L{env.level} 余{env.money}g 目标={target})，进入摆位"
        return ACT_END_BALANCED

    # =========================================================================
    # 子模块实现
    # =========================================================================
    def _find_instant_flip_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
    ) -> int | None:
        if not env.bench:
            return None

        # 0. 纯净跨回合银行自动变现：上回合末存进整备区的银行卡，本回合开局立刻变回现金！
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if u.elite or u.equips or not bool(mask[act]):
                continue
            nm = u.spec.name
            if nm in LOSSLESS_BANK_OPS and target not in u.effective_covenants():
                stored_r = self._banked_in_round.get(nm, 0)
                if stored_r > 0 and stored_r < env.round_num:
                    self._banked_in_round.pop(nm, None)
                    self.last_reason = f"跨回合银行变现「{nm}」(+{u.sell_value()}g)"
                    return act

        # 1. 伊桑即卖抽目标主阵营
        if env.level >= 2 and self._ethan_flips_this_round < 4:
            if env.ethan_virtual_covenant() == target:
                for idx, u in enumerate(env.bench):
                    act = ACT_SELL_START + idx
                    if u.spec.name == "伊桑" and (not u.elite) and (not u.equips) and bool(mask[act]):
                        self._ethan_flips_this_round += 1
                        self.last_reason = f"即卖整备「伊桑」定向抽取【{target}】(L{env.level})"
                        return act

        # 2. 吉星即卖领免费晋升
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if u.spec.name == "吉星" and (not u.equips) and bool(mask[act]):
                self.last_reason = "即卖整备「吉星」领取免费晋升"
                return act

        # 3. 波登可 / 褐果即卖无损传送 +1g 至下回合
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if (
                u.spec.name in TELEPORT_FLIP_OPS
                and (not u.elite)
                and (not u.equips)
                and target not in u.effective_covenants()
                and bool(mask[act])
            ):
                self.last_reason = f"即卖整备「{u.spec.name}」无损传送 +1g 至下回合"
                return act

        # 4. <获得时> 叠层/产装/刷新循环工具卡即卖回收 1g
        if self._stack_flips_this_round < 6:
            for idx, u in enumerate(env.bench):
                act = ACT_SELL_START + idx
                if u.elite or u.equips or not bool(mask[act]):
                    continue
                nm = u.spec.name
                is_target = target in u.effective_covenants()
                if is_target:
                    if nm in st["elite_names"] and st["non_elite_counts"].get(nm, 0) == 1:
                        if self._has_acquire_stack_for(u.spec, target) >= 2 or nm in ACQUIRE_ECO_FLIP_OPS:
                            self._stack_flips_this_round += 1
                            self.last_reason = f"回收已精锐叠层循环卡「{nm}」(+{u.sell_value()}g)"
                            return act
                else:
                    if nm in ACQUIRE_ECO_FLIP_OPS and st["non_elite_counts"].get(nm, 0) == 1 and not u.spec.is_healer:
                        self._stack_flips_this_round += 1
                        self.last_reason = f"回收工具卡「{nm}」(+{u.sell_value()}g)"
                        return act

        # 5. R14-R15 决战全员变现：把成长银行(海沫/宴)与纯经济整备挂件(渡桥/空弦/寒檀)立刻换成决赛资金！
        if env.round_num >= 14:
            for idx, u in enumerate(env.bench):
                act = ACT_SELL_START + idx
                if u.elite or u.equips or not bool(mask[act]):
                    continue
                nm = u.spec.name
                if target in u.effective_covenants():
                    continue
                if nm in (LOSSLESS_BANK_OPS | GROWTH_BANK_OPS | FORESIGHT_BENCH_OPS):
                    self.last_reason = f"决赛 R{env.round_num} 变现整备挂件「{nm}」(+{u.sell_value()}g)"
                    return act
        return None

    def _maybe_sell_toxic_equip(self, env: StrongholdRLEnv, mask: np.ndarray) -> int | None:
        if not env.equip_bag or not bool(mask[ACT_SELL_EQUIP]):
            return None
        weak_idx = min(
            range(len(env.equip_bag)),
            key=lambda i: (env.equip_bag[i].elite, env.equip_bag[i].spec.tier),
        )
        weak_eq = env.equip_bag[weak_idx]
        if (
            weak_eq.spec.name in TOXIC_EQUIPS
            or weak_eq.spec.name in BANNED_EQUIPS
            or weak_eq.spec.n_no_heal
            or weak_eq.spec.n_block < 0
            or weak_eq.spec.n_hp < 0
        ):
            self.last_reason = f"销毁背包禁用/毒装「{weak_eq.spec.name}」"
            return ACT_SELL_EQUIP
        if len(env.equip_bag) >= EQUIP_BAG_CAPACITY and all(len(u.equips) >= MAX_EQUIPS_PER_UNIT for u in env.board):
            if not weak_eq.elite and weak_eq.spec.tier <= 3:
                self.last_reason = f"满装腾背包，清理低阶「{weak_eq.spec.name}」"
                return ACT_SELL_EQUIP
        return None

    def _pick_equip_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        force: bool = False,
    ) -> int | None:
        if not env.equip_bag:
            return None
        can_dps = bool(mask[ACT_EQUIP_DPS])
        can_tank = bool(mask[ACT_EQUIP_TANK])
        if not (can_dps or can_tank):
            return None

        # 前期延迟穿装防污染：在场上还缺本家主力/精锐且背包未满时，暂存背包避免焊死临时过渡杂牌！
        if (
            env.round_num <= 4
            and st["core_board_units"] < (2 if target == "维多利亚" else 3)
            and len(env.equip_bag) < EQUIP_BAG_CAPACITY - 1
            and env.hp >= 18
        ):
            return None

        good_bag = [
            e for e in env.equip_bag
            if e.spec.name not in UNUSABLE_BAG_EQUIPS and (not e.spec.n_no_heal) and e.spec.n_block >= 0 and e.spec.n_hp >= 0
        ]
        if not good_bag:
            return None

        dps_eq = max(env.equip_bag, key=lambda e: e.spec.offensive_score(e.elite))
        tank_eq = max(env.equip_bag, key=lambda e: e.spec.defensive_score(e.elite))
        dps_bad = (
            dps_eq.spec.name in UNUSABLE_BAG_EQUIPS
            or dps_eq.spec.n_no_heal
            or dps_eq.spec.n_block < 0
            or dps_eq.spec.n_hp < 0
        )
        tank_bad = (
            tank_eq.spec.name in UNUSABLE_BAG_EQUIPS
            or tank_eq.spec.n_no_heal
            or tank_eq.spec.n_block < 0
            or tank_eq.spec.n_hp < 0
        )
        if dps_bad and tank_bad:
            return None
        if dps_bad:
            if can_tank:
                self.last_reason = f"避开禁用/不可穿装备，穿戴防装「{tank_eq.spec.name}」"
                return ACT_EQUIP_TANK
            return None
        if tank_bad:
            if can_dps:
                self.last_reason = f"避开禁用/不可穿装备，穿戴攻装「{dps_eq.spec.name}」"
                return ACT_EQUIP_DPS
            return None

        if tank_eq.spec.name in TANK_PREFER_EQUIPS and can_tank:
            self.last_reason = f"给主坦穿戴「{tank_eq.spec.name}」"
            return ACT_EQUIP_TANK
        if dps_eq.spec.offensive_score(dps_eq.elite) >= tank_eq.spec.defensive_score(tank_eq.elite) - 0.05 and can_dps:
            self.last_reason = f"给主C穿戴「{dps_eq.spec.name}」"
            return ACT_EQUIP_DPS
        if can_tank:
            self.last_reason = f"给主坦穿戴「{tank_eq.spec.name}」"
            return ACT_EQUIP_TANK
        if force and can_dps:
            self.last_reason = f"穿戴装备「{dps_eq.spec.name}」"
            return ACT_EQUIP_DPS
        return None

    def _maybe_upgrade_level(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        cannot_mode: int,
        *,
        early_priority: bool,
    ) -> int | None:
        if env.level >= 6 or env.round_num >= TOTAL_ROUNDS:
            return None

        r = env.round_num
        lv = env.level
        uc = env.upgrade_cost
        hp = env.hp
        board_n = len(env.board)
        elites = st["board_elites"]

        has_must_buy_now = any(cb and sc >= 120.0 for sc, _, _, _, cb in scored_cards)

        if early_priority:
            if has_must_buy_now or lv >= 4:
                return None
            want_early = False
            if lv == 1 and ((r == 2 and uc <= 3 and board_n >= 1) or (r >= 3 and uc <= 3)):
                want_early = True
            elif lv == 2 and ((r == 5 and uc <= 4 and board_n >= 4) or (r >= 6 and uc <= 4)):
                want_early = True
            elif lv == 3 and ((r == 7 and uc <= 7 and board_n >= 6 and hp >= 14) or (r >= 8 and uc <= 5 and board_n >= 6)):
                want_early = True
            if not want_early:
                return None
            if cannot_mode >= 1 and (env.money - uc) < 5 and uc > 3:
                return None
            if bool(mask[ACT_UPGRADE]):
                self.last_reason = f"准点抢升 L{lv}->L{lv + 1} 开槽(R{r}, 费{uc}g)"
                return ACT_UPGRADE
            return None

        want_upgrade = False
        max_willing_cost = 0

        if lv == 1:
            if r >= 2:
                want_upgrade = True
                max_willing_cost = 3 if r == 2 else 5
        elif lv == 2:
            if r >= 4 and board_n >= 4:
                want_upgrade = True
                max_willing_cost = 6 if (r == 4 and hp >= 20) else 8
        elif lv == 3:
            if r >= 6 and board_n >= 6:
                want_upgrade = True
                max_willing_cost = 7 if (r == 6 and hp >= 20 and elites >= 1) else (7 if r == 7 else 9)
        elif lv == 4:
            if uc <= 2 and r >= 12:
                want_upgrade = True
                max_willing_cost = 2
            elif elites >= 5 and st["target_eff_count"] >= 6 and r >= 12 and uc <= 6:
                want_upgrade = True
                max_willing_cost = 6
            elif target in T5_HEAVY_FACTIONS and elites >= 4 and st["target_eff_count"] >= 6 and r >= 12 and uc <= 5:
                want_upgrade = True
                max_willing_cost = 5
        elif lv == 5:
            if uc <= 3 and r >= 13:
                want_upgrade = True
                max_willing_cost = 3
            elif elites >= 5 and st["target_eff_count"] >= 6 and r >= 13 and uc <= 6:
                want_upgrade = True
                max_willing_cost = 6

        if not want_upgrade or uc > max_willing_cost:
            return None

        if cannot_mode >= 1 and (env.money - uc) < 5 and uc > 2:
            return None

        if bool(mask[ACT_UPGRADE]):
            self.last_reason = f"节奏升本 L{lv}->L{lv + 1} (R{r}, 费{uc}g, 精锐={elites})"
            return ACT_UPGRADE

        deficit = uc - env.money
        if 0 < deficit <= 3 and lv <= 3 and cannot_mode == 0 and r <= 10:
            liquid = self._liquid_bench_gold(env, mask, target, st, urgent=False)
            if liquid >= deficit:
                sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=False)
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"变现「{u.spec.name}」凑钱升 {lv + 1} 本"
                    return sell_act
        return None

    def _maybe_paid_refresh(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        cannot_mode: int,
    ) -> int | None:
        if not bool(mask[ACT_REFRESH]):
            return None
        if env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st):
            return None

        rc = int(env.refresh_cost)
        rem_after = env.money - rc

        if cannot_mode >= 1 and rem_after < 5:
            return None

        liquid_extra = self._liquid_bench_gold(env, mask, target, st, urgent=False)
        min_rem = 2 if (env.level <= 4 or env.round_num >= 13) else 3
        if rem_after + liquid_extra < min_rem:
            return None

        if env.round_num == 1 and rem_after < 2:
            return None

        if (
            env.level >= 3
            or env.round_num >= 3
            or st["target_eff_count"] < 6
            or st["board_elites"] < 5
        ):
            self.last_reason = f"4本超频搜牌寻【{target}】精锐/核心(L{env.level} 刷后余{rem_after}g)"
            return ACT_REFRESH
        return None

    def _rescue_leftover_gold(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
    ) -> int | None:
        if env.round_num < TOTAL_ROUNDS:
            for _sc, s, card, eff_p, can_buy in scored_cards:
                if can_buy and card.name == "见钱眼开玩偶" and eff_p <= env.money:
                    self.last_reason = f"尾款存钱：购入「见钱眼开玩偶」({eff_p}g)"
                    return ACT_BUY_START + s

            if len(env.board) >= env.deploy_cap and st["bench_free"] >= 1:
                for bname in ("真理", "至简", "温蒂", "铸铁", "海沫", "宴", "波登可", "褐果"):
                    for _sc, s, card, eff_p, can_buy in scored_cards:
                        if can_buy and card.name == bname and eff_p <= env.money and card.op_spec is not None:
                            if self._would_stage2_hijack_tool(env, card.op_spec, st):
                                continue
                            if bname in LOSSLESS_BANK_OPS and target not in card.op_spec.core_covenants:
                                self._banked_in_round[bname] = int(env.round_num)
                            self.last_reason = f"尾款存钱：整备区安全购入「{card.name}」({eff_p}g)"
                            return ACT_BUY_START + s

        for sc, s, card, eff_p, can_buy in scored_cards:
            if not can_buy:
                continue
            if card.kind == "equipment" and card.eq_spec is not None:
                if card.name in TOXIC_EQUIPS or card.name in NOOP_SHOP_EQUIPS or card.eq_spec.is_coin:
                    continue
                if card.eq_spec.is_id_card or (
                    (card.name in ONE_GOLD_VALUE_EQUIPS or sc > -4.0)
                    and (st["open_equip_slots"] > 0 or card.name in st["non_elite_eq_names"])
                ):
                    self.last_reason = f"尾款购入装备「{card.name}」({eff_p}g)"
                    return ACT_BUY_START + s

        for sc, s, card, eff_p, can_buy in scored_cards:
            if not can_buy or card.kind != "operator" or card.op_spec is None:
                continue
            if card.name in (LOSSLESS_BANK_OPS | TELEPORT_FLIP_OPS | {"伊桑"}) and (
                len(env.board) < env.deploy_cap or self._would_stage2_hijack_tool(env, card.op_spec, st)
            ):
                continue
            if sc > 0.0:
                self.last_reason = f"尾款购入「{card.name}」({eff_p}g)"
                return ACT_BUY_START + s
            if target in card.op_spec.core_covenants and st["bench_free"] >= 1:
                self.last_reason = f"尾款购入本家「{card.name}」防废金({eff_p}g)"
                return ACT_BUY_START + s

        if (
            env.money >= env.refresh_cost
            and env.round_num < TOTAL_ROUNDS
            and bool(mask[ACT_REFRESH])
            and not (env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st))
        ):
            self.last_reason = f"尾款余 {env.money}g 刷店看下轮冻结目标"
            return ACT_REFRESH

        if env.round_num < TOTAL_ROUNDS and env.level < 4 and bool(mask[ACT_UPGRADE]):
            self.last_reason = f"尾款升至 {env.level + 1} 本防清零({env.upgrade_cost}g)"
            return ACT_UPGRADE

        return None

    def _has_high_value_unaffordable_card(
        self,
        env: StrongholdRLEnv,
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        target: str,
        st: dict[str, Any],
    ) -> bool:
        for sc, _s, card, eff_p, _can_buy in scored_cards:
            if eff_p <= env.money:
                continue
            if card.name in ("人事部文档", "魔王", "拟态物质"):
                return True
            if card.name == "天马之枪" and "天马之盔" in st["all_eq_names"]:
                return True
            if card.name == "天马之盔" and "天马之枪" in st["all_eq_names"]:
                return True
            if card.kind == "operator" and card.op_spec is not None:
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if st["non_elite_counts"].get(card.name, 0) >= need_m and (
                    target in card.op_spec.core_covenants or card.name in GOLDEN_AUX_BOARD_OPS or card.tier >= 4
                ):
                    return True
                if target in card.op_spec.core_covenants and card.name not in st["owned_names"] and (
                    st["target_eff_count"] < 6 or card.tier >= 4
                ):
                    return True
                if target in card.op_spec.core_covenants and card.name not in st["elite_names"] and st["non_elite_counts"].get(card.name, 0) >= 1:
                    return True
                if sc >= 72.0:
                    return True
            elif card.kind == "equipment" and sc >= 62.0:
                return True
        return False

    # =========================================================================
    # 整备区安全变现 / 腾格管理
    # =========================================================================
    def _bench_unit_keep_priority(
        self,
        env: StrongholdRLEnv,
        u: UnitInst,
        target: str,
        st: dict[str, Any],
    ) -> tuple[int, float]:
        name = u.spec.name
        is_target = target in u.effective_covenants()
        is_harmony = "调和" in u.effective_covenants()
        cnt_same_name_all = sum(1 for x in st["all_u"] if x.spec.name == name)

        if u.equips:
            return (5, 500.0 + u.combat_power)
        if is_harmony:
            return (5, 450.0 + u.combat_power)
        if u.elite and is_target:
            return (5, 400.0 + u.spec.tier * 20.0)
        if is_target and cnt_same_name_all == 1 and st["target_eff_count"] <= 6:
            return (5, 350.0 + u.spec.tier * 15.0)
        if u.spec.is_healer and st["healer_count"] <= 1 and not st["has_touch"]:
            return (5, 320.0)
        if env.round_num <= 12:
            if "远见" in u.effective_covenants() and st["foresight_cnt"] == 2 and cnt_same_name_all == 1:
                return (4, 240.0)
            if "奇迹" in u.effective_covenants() and st["miracle_cnt"] == 2 and cnt_same_name_all == 1:
                return (4, 230.0)

        if name in LOSSLESS_BANK_OPS and not u.elite:
            if (not is_target) or cnt_same_name_all >= 2 or st["target_eff_count"] > 6:
                return (0, -float(u.sell_value()))
        if name in GROWTH_BANK_OPS and not u.elite and (not is_target or st["target_eff_count"] > 6):
            return (0, 2.0 - float(u.sell_value()) * 0.5)

        if name in GOLDEN_AUX_BOARD_OPS and not u.elite:
            if env.round_num >= 14 and st["non_elite_counts"].get(name, 0) == 1:
                return (1, 10.0)
            return (4, 220.0 + st["non_elite_counts"].get(name, 0) * 30.0)

        if is_target:
            if name in st["elite_names"] and not u.elite:
                return (1, 12.0 + u.spec.tier * 2.0)
            if st["non_elite_counts"].get(name, 0) >= 2:
                return (4, 260.0 + u.spec.tier * 20.0)
            if cnt_same_name_all >= 2:
                return (3, 100.0 + u.spec.tier * 15.0)
            return (3, 120.0 + u.spec.tier * 15.0)

        if u.elite:
            return (3, 140.0 + u.spec.tier * 10.0)
        if st["non_elite_counts"].get(name, 0) >= 2 and u.spec.tier >= 3 and env.round_num < 14:
            return (2, 70.0 + u.spec.tier * 10.0)
        return (1, float(u.spec.tier) * 5.0 + u.combat_power * 0.1)

    def _liquid_bench_gold(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        urgent: bool = False,
    ) -> int:
        max_lvl = 2 if urgent else 1
        total = 0
        for idx, u in enumerate(env.bench):
            if not bool(mask[ACT_SELL_START + idx]):
                continue
            lvl, _ = self._bench_unit_keep_priority(env, u, target, st)
            if lvl <= max_lvl:
                total += int(u.sell_value())
        return total

    def _find_bank_or_expendable_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        urgent: bool = False,
    ) -> int | None:
        max_lvl = 2 if urgent else 1
        best_act: int | None = None
        best_key: tuple[int, float, int] | None = None
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if not bool(mask[act]):
                continue
            lvl, sub = self._bench_unit_keep_priority(env, u, target, st)
            if lvl > max_lvl:
                continue
            key = (lvl, sub, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        return best_act

    def _find_expendable_bench_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        allow_bank: bool = True,
        urgent: bool = False,
    ) -> int | None:
        max_lvl = 3 if urgent else 1
        best_act: int | None = None
        best_key: tuple[int, float, int] | None = None
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if not bool(mask[act]):
                continue
            lvl, sub = self._bench_unit_keep_priority(env, u, target, st)
            if (not allow_bank) and lvl == 0:
                continue
            if lvl > max_lvl:
                continue
            key = (lvl, sub, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        return best_act
