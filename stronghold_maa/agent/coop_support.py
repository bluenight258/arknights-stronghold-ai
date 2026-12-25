"""
===============================================================================
联机模式共享支持模块（coop_support.py）
===============================================================================
集中维护单人/联机通用配置与联机专属能力，确保单人默认逻辑零回归：
  1. 玩法模式归一化（solo / coop）与联机管线低延时覆写（含禁进单人节点、禁盲点中心悬赏）；
  2. 通用最新 AI 模型白名单（原版 AlphaArk、血狼多策略、三款最新通用 tiny3）与有序备选策略链；
  3. 联机 6 选项悬赏/奖励动态布局聚类（自动适配 2x3 与 1x6，不猜造未确认坐标）与置灰/错位保护。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

PLAY_MODE_SOLO = "solo"
PLAY_MODE_COOP = "coop"
VALID_PLAY_MODES: tuple[str, str] = (PLAY_MODE_SOLO, PLAY_MODE_COOP)

# 单人 / 联机共享展示的最新通用 AI 模型（旧十阵营与专精保留磁盘权重，仅移出展示表）
UNIVERSAL_ALPHAARK_IDS: tuple[str, ...] = (
    "alphaark",
    "alphaark_stable",
    "alphaark_bloodwolf",
)
UNIVERSAL_ONNX_FILENAMES: tuple[str, ...] = (
    "solo20_junge_tiny3.onnx",
    "solo20_tiny3_recruit.onnx",
    "solo20_tiny3_facing.onnx",
)

# 血狼多策略权重真实支持的 14 个非复奏策略（与 alphaark_policy.BLOODWOLF_BANDS 严格对齐）
BLOODWOLF_SUPPORTED_STRATEGIES: tuple[str, ...] = (
    "band_harold",
    "band_damaztic",
    "band_amiya",
    "band_sarkazb",
    "band_ioleta",
    "band_jesica",
    "band_weakness",
    "band_bond",
    "band_kjerag",
    "band_mlynar",
    "band_smith",
    "band_lmlee",
    "band_pepe",
    "band_cannot",
)
BLOODWOLF_SUPPORTED_SET: frozenset[str] = frozenset(BLOODWOLF_SUPPORTED_STRATEGIES)

# 联机自动选策默认有序备选表（全部来自已有真实可选数据，严禁编造策略 ID）：
# - 原版 AlphaArk：复奏优先，原版权重原生直跑全策略，无需热切血狼
COOP_ALPHAARK_DEFAULT_FALLBACKS: tuple[str, ...] = (
    "band_bonus",
    "band_amiya",
    "band_ioleta",
    "band_sarkazb",
    "band_weakness",
    "band_cannot",
    "band_smith",
    "band_lmlee",
    "band_harold",
    "band_damaztic",
    "band_jesica",
    "band_kjerag",
    "band_mlynar",
    "band_pepe",
    "band_bond",
)

# - 血狼电表倒转超叠版（P2 速杀超叠）：复奏优先且原生支持全策略，与原版互不串台
COOP_BLOODWOLF_DEFAULT_FALLBACKS: tuple[str, ...] = (
    "band_bonus",
    "band_amiya",
    "band_ioleta",
    "band_sarkazb",
    "band_weakness",
    "band_harold",
    "band_damaztic",
    "band_cannot",
    "band_smith",
    "band_lmlee",
    "band_jesica",
    "band_kjerag",
    "band_mlynar",
    "band_pepe",
    "band_bond",
)

# - 通用 tiny3 ONNX：复奏优先，阿米娅第一备选，随后为 V5 完整建模通用被动策略
COOP_ONNX_DEFAULT_FALLBACKS: tuple[str, ...] = (
    "band_bonus",
    "band_amiya",
    "band_ioleta",
    "band_sarkazb",
    "band_weakness",
    "band_amedic",
    "band_cannot",
    "band_smith",
    "band_lmlee",
)

# 联机专属低延时参数（仅在 play_mode == "coop" 生效；单人保持原默认值不变）
COOP_PIPELINE_POST_DELAYS_MS: dict[str, int] = {
    "Stronghold_WaitRestPhase": 650,
    "Stronghold_ExecuteRestTurn": 400,
    "Stronghold_PickReward": 350,
    "Stronghold_PickStrategy": 400,
    "Stronghold_AutoStrategyConfirm": 500,
    "Stronghold_ClickConfirmBtn": 500,
    "Stronghold_ClickConfirmIconFallback": 500,
    "Stronghold_RecordBanCovenants": 500,
}

# 官方联机回合准备倒计时（来源：models/alphaark/data/config.json mode_multi_abyss / hard / normal / funny）
COOP_ROUND_PREP_TIME_SEC: dict[int, float] = {
    1: 65.0,
    2: 65.0,
    3: 65.0,
    4: 95.0,
    5: 95.0,
    6: 100.0,
    7: 105.0,
    8: 105.0,
    9: 125.0,
    10: 125.0,
    11: 125.0,
    12: 125.0,
    13: 150.0,
    14: 195.0,
    15: 215.0,
}
COOP_SPECIAL_FIRST_PICK_SEC = 30.0
COOP_SPECIAL_OTHER_PICK_SEC = 16.0
COOP_MAX_AUTO_HEALS = 1
COOP_ONNX_RESERVE_SEC = 18.0
COOP_ALPHAARK_RESERVE_SEC = 20.0
COOP_SELF_HEAL_MIN_REMAINING_SEC = 35.0
COOP_SKIP_REPOSITION_REMAINING_SEC = 14.0


def coop_turn_prep_limit_sec(round_num: int | None) -> float:
    """返回官方联机当前回合的准备阶段倒计时上限（秒）。未知回合按保守下限 65s 估算。"""
    if round_num is None:
        return 65.0
    try:
        r = int(round_num)
    except (TypeError, ValueError):
        return 65.0
    if r <= 0:
        return 65.0
    if r >= 15:
        return 215.0
    return float(COOP_ROUND_PREP_TIME_SEC.get(r, 65.0))


def coop_turn_budget_status(
    round_num: int | None,
    elapsed_sec: float,
    *,
    is_alphaark: bool = False,
) -> dict[str, Any]:
    """
    计算联机当前休整回合的剩余时间与安全收口档位（仅联机生效，单人不调用）：
      - stop_shop: 已触达收口红线（预留部署+点准备时间），应安全结束继续采购进入收尾；
      - allow_self_heal: 剩余时间是否仍足够发起耗时 25–35s 的全盘详情对账；
      - skip_reposition: 剩余时间已极紧（<14s），跳过耗时的全盘二次换位直接就绪；
      - max_entry_verify_cells: 联机回合开头摆阵回核格数上限（避免开头光回核就吃掉过多倒计时）。
    """
    limit_sec = coop_turn_prep_limit_sec(round_num)
    elapsed = max(0.0, float(elapsed_sec))
    remaining = max(0.0, limit_sec - elapsed)
    reserve = COOP_ALPHAARK_RESERVE_SEC if is_alphaark else COOP_ONNX_RESERVE_SEC
    return {
        "limit_sec": limit_sec,
        "elapsed_sec": elapsed,
        "remaining_sec": remaining,
        "reserve_sec": reserve,
        "stop_shop": remaining <= reserve,
        "allow_self_heal": remaining >= COOP_SELF_HEAL_MIN_REMAINING_SEC,
        "skip_reposition": remaining < COOP_SKIP_REPOSITION_REMAINING_SEC,
        "max_entry_verify_cells": 2 if elapsed >= 20.0 else 5,
    }

# 联机必须禁用的节点：防误进单人模拟 + 禁用盲点屏幕中心(w//2, h//2)的旧三选一悬赏兜底
COOP_DISABLED_PIPELINE_NODES: tuple[str, ...] = (
    "Stronghold_FlowSelectSoloTab",
    "Stronghold_FlowEnterSoloSim",
    "Stronghold_FlowStartSimulation",
    "Stronghold_FlowStartSimulationOcr",
    "Stronghold_PickBounty",
    "Stronghold_ConfirmBountyBtn",
    "Stronghold_PickBountySecondTap",
)

COOP_WAIT_STABILITY_TIMEOUT_SEC = 0.45
COOP_WAIT_STABILITY_POLL_SEC = 0.04
COOP_SCROLL_WAIT_MS = 160
COOP_SCROLL_STABILITY_TIMEOUT_SEC = 0.40
COOP_SCROLL_STABILITY_POLL_SEC = 0.05
COOP_PICK_CLICK_WAIT_MS = 250
COOP_PICK_CONFIRM_WAIT_MS = 350
COOP_PREVIEW_MIN_INTERVAL_SEC = 0.5

# 联机选策/选奖状态识别关键词
COOP_WAIT_OTHER_TOKENS: tuple[str, ...] = (
    "等待其他",
    "等待队友",
    "他人的选择",
    "其他博士正在选择",
    "等待玩家",
    "等待选择",
    "正在决策",
    "当前无法进行选择",
    "无法进行选择",
)
COOP_MY_TURN_TOKENS: tuple[str, ...] = (
    "当前轮到你决策",
    "轮到你决策",
    "轮到你选择",
    "请做出选择",
    "请选择策略",
)
COOP_STRATEGY_WAIT_HEADER_TOKENS: tuple[str, ...] = (
    "正在选择策略",
    "等待其他",
    "等待队友",
)
COOP_STRATEGY_LOCKED_TOKENS: tuple[str, ...] = (
    "未解锁",
    "暂未解锁",
    "尚未解锁",
    "解锁条件",
    "已禁用",
    "不可用",
    "本模式不可用",
    "已被禁用",
    "已被选择",
    "已被选",
    "已被占用",
    "已被他人",
    "队友已选",
    "他人已选",
)
COOP_REWARD_TAKEN_TOKENS: tuple[str, ...] = (
    "已被选择",
    "已被选",
    "不可选",
    "已占用",
    "已领取",
    "已售罄",
    "已被队友",
    "他人已选",
)
_REWARD_SELECTED_STATE_TOKENS: tuple[str, ...] = (
    "当前选择",
    "已选择",
    "已选定",
)
_REWARD_HUD_NOISE_TOKENS: tuple[str, ...] = (
    "收起",
    "展开",
    "交流",
    "LEVEL",
    "可放置角色",
    "剩余可放置",
    "当前选择",
    "已选择",
    "已选定",
    "当前轮到你决策",
    "轮到你决策",
    "正在决策",
    "当前无法进行选择",
    "无法进行选择",
    "倒计时结束仍未选定",
    "计时结束仍未选定将自动分配",
    "计时结束仍未选定",
    "倒计时结束",
    "选定后将无法更改",
    "无需消耗资金",
    "获得装备补给",
    "选定悬赏目标",
    "定悬赏目标",
    "获取额外奖励",
    "进行协同调整",
    "做好迎战准备",
)
_TOP_BANNER_NOISE_HINTS: tuple[str, ...] = (
    "选择",
    "决策",
    "目标",
    "计时",
    "倒计时",
    "自动分配",
    "补给",
    "商店",
    "指令",
    "协同",
    "迎战",
    "准备",
    "轮到",
    "无法更改",
    "额外奖励",
    "无需消耗",
    "博士",
)
_CONFIRM_TEXT_RE = re.compile(r"^(确认选择|确认|确定|选定|领取|领取奖励|选择)$")
_VALID_TEXT_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def normalize_play_mode(
    raw: Any = None,
    *,
    zone: Any = None,
    coop_flag: bool = False,
    game_mode: Any = None,
) -> str:
    """将玩法模式统一归一为 'solo' 或 'coop'，默认回退 'solo'。"""
    for candidate in (raw, zone):
        txt = str(candidate or "").strip().lower()
        if txt in (PLAY_MODE_COOP, "multi", "4p"):
            return PLAY_MODE_COOP
        if txt in (PLAY_MODE_SOLO, "single"):
            return PLAY_MODE_SOLO
    gm = str(game_mode or "").strip().lower()
    if gm.startswith("mode_multi") or "coop" in gm:
        return PLAY_MODE_COOP
    if coop_flag:
        return PLAY_MODE_COOP
    return PLAY_MODE_SOLO


def parse_strategy_fallbacks(raw: Any) -> tuple[str, ...]:
    """解析前端数组或 CLI 逗号字符串格式的备选策略 ID 列表，保持原顺序去重。"""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [seg.strip() for seg in raw.replace("，", ",").split(",") if seg.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(seg or "").strip() for seg in raw if str(seg or "").strip()]
    else:
        return ()
    seen: set[str] = set()
    out: list[str] = []
    for sid in items:
        if sid.startswith("band_") and sid not in seen:
            seen.add(sid)
            out.append(sid)
    return tuple(out)


def default_coop_fallbacks_for_model(model_path: str) -> tuple[str, ...]:
    """返回指定模型在联机模式下的默认有序策略表（全为已核实可用策略）。"""
    low = str(model_path or "").strip().lower()
    if low == "alphaark_bloodwolf":
        return COOP_BLOODWOLF_DEFAULT_FALLBACKS
    if low in ("alphaark", "alphaark_stable"):
        return COOP_ALPHAARK_DEFAULT_FALLBACKS
    return COOP_ONNX_DEFAULT_FALLBACKS


def build_coop_strategy_priority(
    model_path: str,
    *,
    explicit_strategy: str = "",
    user_fallbacks: Any = None,
    allow_model_handoff: bool = True,
    lock_strategy: bool = False,
) -> tuple[str, ...]:
    """
    构造联机选策有序候选链：
      - 原版 alphaark 与血狼电表倒转版均已解除复奏锁定，支持自由组合全部官方 band_* 策略；
      - allow_model_handoff 形参仅保留向后兼容并忽略，不再锁定复奏或触发跨模型热切；
      - 若开启 lock_strategy 且提供了具体策略，直接返回 (explicit,)，优先级严格高于一切备选顺位与 AI；
      - 用户提供非空备选列表时：
        * 若显式首选属于该模型默认备选池却未出现在用户列表中（即用户显式停用的默认策略），绝不复活；
        * 若显式首选不在默认备选池中（其余官方策略），或已包含在用户列表中，则排在首位优先尝试；
      - 未指定备选时使用模型默认顺位，仍可指定任意其他官方策略作为首选。
    """
    del allow_model_handoff
    low = str(model_path or "").strip().lower()
    explicit = str(explicit_strategy or "").strip()
    if explicit.lower() in ("", "auto", "default"):
        explicit = ""
    if lock_strategy and explicit and explicit.startswith("band_"):
        return (explicit,)
    parsed_user = parse_strategy_fallbacks(user_fallbacks)
    default_chain = default_coop_fallbacks_for_model(low)
    default_set = frozenset(default_chain)
    raw_chain: list[str] = []
    if explicit and explicit.startswith("band_"):
        if (not parsed_user) or (explicit in parsed_user) or (explicit not in default_set):
            raw_chain.append(explicit)
    raw_chain.extend(parsed_user or default_chain)

    seen: set[str] = set()
    result: list[str] = []
    for sid in raw_chain:
        if not sid or sid in seen:
            continue
        seen.add(sid)
        result.append(sid)
    return tuple(result)


def build_coop_pipeline_override(common_param: dict[str, Any]) -> dict[str, Any]:
    """
    构造联机模式专属 MAA pipeline 覆写：
      - 禁用独立模拟/开始模拟入口，防止联机误进单人；
      - 禁用旧三选一悬赏盲点中心兜底节点，统一走 6 选项动态识别；
      - 收紧轮询与交互 post_delay，降低 16 秒悬赏/奖励与 65 秒休整倒计时超时风险。
    """
    nodes: dict[str, Any] = {}
    for node_name in COOP_DISABLED_PIPELINE_NODES:
        nodes[node_name] = {"enabled": False}
    for node_name, delay_ms in COOP_PIPELINE_POST_DELAYS_MS.items():
        nodes.setdefault(node_name, {})["post_delay"] = int(delay_ms)
    # 确保确认弹窗受热开关保护，同时保留收紧后的 post_delay
    for confirm_node in ("Stronghold_ClickConfirmBtn", "Stronghold_ClickConfirmIconFallback"):
        nodes[confirm_node].update(
            {
                "action": "Custom",
                "custom_action": "Stronghold_GuardedClick",
                "custom_action_param": {"step": "ready"},
            }
        )
    nodes["Stronghold_AutoStrategyConfirm"]["custom_action_param"] = {**common_param, "dry_run": False}
    return nodes


@dataclass
class _LineBox:
    boxes: list[Any]
    x0: int
    y0: int
    x1: int
    y1: int
    text: str

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def w(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def h(self) -> int:
        return max(1, self.y1 - self.y0)


@dataclass
class _CardCluster:
    lines: list[_LineBox]
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def w(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def h(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def all_boxes(self) -> list[Any]:
        out: list[Any] = []
        for ln in self.lines:
            out.extend(ln.boxes)
        return out

    @property
    def joined_text(self) -> str:
        return " ".join(ln.text for ln in self.lines if ln.text).strip()

    def add_line(self, ln: _LineBox) -> None:
        self.lines.append(ln)
        self.x0 = min(self.x0, ln.x0)
        self.y0 = min(self.y0, ln.y0)
        self.x1 = max(self.x1, ln.x1)
        self.y1 = max(self.y1, ln.y1)


@dataclass(frozen=True)
class CoopRewardClusterResult:
    layout: str
    waiting_for_others: bool
    confirm_point: tuple[int, int] | None
    confirm_lit: bool
    all_options: list[Any] = field(default_factory=list)
    selectable_options: list[Any] = field(default_factory=list)
    skipped_reasons: list[str] = field(default_factory=list)


def _rect_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def is_coop_inline_confirm(text: str, cy: float, height: int, *, top: int = 0) -> bool:
    """选中的卡片会向上抬起，在自身底部显示「确认选择」。两行都可能出现。"""
    label = text.replace(" ", "").strip().lstrip("☑☐✓✔√□▢口囗")
    rel_cy = cy - top
    return label == "确认选择" and 0.36 * height <= rel_cy <= 0.95 * height


def _resolve_coop_viewport(
    img: np.ndarray,
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """解析联机视觉检测的有效 16:9 视口 (vx, vy, vw, vh)；标准 16:9 保持 (0, 0, w, h) 零偏移。"""
    h, w = img.shape[:2]
    if viewport is not None and len(viewport) == 4:
        vx, vy, vw, vh = (int(viewport[0]), int(viewport[1]), int(viewport[2]), int(viewport[3]))
        vx = max(0, min(max(0, w - 1), vx))
        vy = max(0, min(max(0, h - 1), vy))
        vw = max(1, min(w - vx, vw))
        vh = max(1, min(h - vy, vh))
        return (vx, vy, vw, vh)
    from agent.roi_store import compute_preset_viewport, detect_active_viewport

    det = detect_active_viewport(img)
    if det is not None:
        return det
    return compute_preset_viewport(w, h, "auto")


def _check_button_lit(
    img: np.ndarray,
    pt: tuple[int, int],
    *,
    viewport: tuple[int, int, int, int] | None = None,
) -> bool:
    """支持青绿、琥珀金/暖黄及高对比高亮白字确认键，仅拦截明显低亮暗灰禁用按钮。"""
    h, w = img.shape[:2]
    _vx, _vy, vw, vh = _resolve_coop_viewport(img, viewport)
    cx, cy = pt
    rx0, rx1 = max(0, cx - int(vw * 0.045)), min(w, cx + int(vw * 0.045))
    ry0, ry1 = max(0, cy - int(vh * 0.03)), min(h, cy + int(vh * 0.03))
    patch = img[ry0:ry1, rx0:rx1]
    if patch.size == 0:
        return False
    b_c = patch[:, :, 0].astype(np.float32)
    g_c = patch[:, :, 1].astype(np.float32)
    r_c = patch[:, :, 2].astype(np.float32)
    rgb_max = np.maximum(np.maximum(b_c, g_c), r_c)
    rgb_min = np.minimum(np.minimum(b_c, g_c), r_c)
    teal_ratio = float(((g_c > 110.0) & (g_c > r_c + 12.0)).mean())
    warm_ratio = float(((r_c > 135.0) & (r_c > b_c + 25.0) & (g_c >= 75.0)).mean())
    bright_ratio = float((rgb_max > 150.0).mean())
    white_hi_ratio = float((rgb_min >= 185.0).mean())
    p95_v = float(np.percentile(rgb_max, 95))
    p10_v = float(np.percentile(rgb_max, 10))
    high_contrast_white = (white_hi_ratio >= 0.025) and (p95_v >= 200.0) and ((p95_v - p10_v) >= 90.0)
    return (teal_ratio >= 0.08) or (warm_ratio >= 0.08) or (bright_ratio >= 0.25) or high_contrast_white


def _sample_card_visual_stats(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, float]:
    """采样卡片观测区域亮度与高饱和像素占比，返回 (p90_v, mean_v, sat_hi_ratio)。"""
    return _sample_card_coop_visual_stats(img, bbox, viewport=viewport)[:3]


def _sample_card_coop_visual_stats(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """
    采样联机 6 选卡片的综合视觉特征，同时覆盖两类已被选走表现：
      - 实机客户端（R3 道具补给 / R9 悬赏决策真图实证）：正常卡为深炭灰底（med≈24–32, light_gray<0.10），
        被队友选走后整卡蒙上浅灰层（med≈147, light_gray≈0.73–0.91）且右上边缘出现彩色玩家圆头像角标；
      - 传统暗灰置灰卡：整体低亮低饱和（p90 远低于同屏活跃卡）。
    返回 (p90_v, mean_v, sat_hi_ratio, med_v, light_gray_ratio, avatar_color_ratio, bright_ratio)。
    """
    h, w = img.shape[:2]
    _vx, _vy, vw, vh = _resolve_coop_viewport(img, viewport)
    x0, y0, x1, y1 = bbox
    pad_x = max(6, int(round((x1 - x0) * 0.08)))
    pad_y = max(6, int(round((y1 - y0) * 0.12)))
    rx0 = max(0, x0 - pad_x)
    ry0 = max(0, y0 - pad_y)
    rx1 = min(w, x1 + pad_x)
    ry1 = min(h, y1 + pad_y)
    patch = img[ry0:ry1, rx0:rx1]
    if patch.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    rgb_max = patch.max(axis=2).astype(np.float32)
    rgb_min = patch.min(axis=2).astype(np.float32)
    delta = rgb_max - rgb_min
    sat = np.where(rgb_max > 1.0, (delta / np.maximum(rgb_max, 1.0)) * 255.0, 0.0)
    p90_v = float(np.percentile(rgb_max, 90))
    mean_v = float(rgb_max.mean())
    med_v = float(np.median(rgb_max))
    sat_hi_ratio = float(((sat >= 45.0) & (rgb_max >= 80.0)).mean())
    bright_ratio = float((rgb_max >= 170.0).mean())
    light_gray_ratio = float(((rgb_max >= 120.0) & (rgb_max <= 220.0) & (sat < 30.0)).mean())

    # 卡片右上角玩家占坑圆头像区（位于文字聚类框右侧偏上位置）
    ax0 = max(0, x1 - max(55, int(round(vw * 0.065))))
    ax1 = min(w, x1 + max(18, int(round(vw * 0.022))))
    ay0 = max(0, y0 - max(55, int(round(vh * 0.105))))
    ay1 = max(ay0 + 1, min(h, y0 - max(6, int(round(vh * 0.012)))))
    ap = img[ay0:ay1, ax0:ax1]
    if ap.size > 0:
        ap_max = ap.max(axis=2).astype(np.float32)
        ap_min = ap.min(axis=2).astype(np.float32)
        ap_sat = np.where(ap_max > 1.0, ((ap_max - ap_min) / np.maximum(ap_max, 1.0)) * 255.0, 0.0)
        avatar_color_ratio = float(((ap_sat >= 65.0) & (ap_max >= 90.0)).mean())
    else:
        avatar_color_ratio = 0.0
    return p90_v, mean_v, sat_hi_ratio, med_v, light_gray_ratio, avatar_color_ratio, bright_ratio


def is_coop_spectator_view(
    image: Any,
    *,
    viewport: tuple[int, int, int, int] | None = None,
) -> bool:
    """联机观战底栏同时有青色底、左侧亮蓝眼睛和白色队友名。"""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return False
    h, w = image.shape[:2]
    if h < 180 or w < 320:
        return False
    vx, vy, vw, vh = _resolve_coop_viewport(image, viewport)
    if vh < 180 or vw < 320:
        return False
    # 眼睛与昵称分区取样，避免仅凭某张蓝色商店卡判定观战。
    y0 = max(0, min(h, vy + int(vh * .84)))
    y1 = max(y0 + 1, min(h, vy + int(vh * .868)))
    x0 = max(0, min(w, vx + int(vw * .389)))
    x1 = max(x0 + 1, min(w, vx + int(vw * .611)))
    bar = image[y0:y1, x0:x1, :3]
    if bar.size == 0:
        return False
    b, g, r = bar.astype(np.int16).transpose(2, 0, 1)
    teal = (b >= 105) & (g >= 95) & (b - r > 55) & (g - r > 45) & (np.abs(g - b) < 58)
    if teal.mean() < .64:
        return False
    eye = (b > 205) & (g > 156) & (r < 83)
    text = (b > 179) & (g > 179) & (r > 163)
    return bool(eye[:, :bar.shape[1] // 6].mean() > .07 and text[:, bar.shape[1] // 4:].mean() > .015)


def _check_coop_top_right_turn_teal(
    img: np.ndarray,
    *,
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[bool, float]:
    """
    检测联机 6 选弹窗右上角「当前轮到你决策」青绿色高亮条（R3/R9 真图实证：本方轮次≈0.104，队友轮次≈0.001）。
    锚定有效视口 (vx, vy, vw, vh)，兼容 4:3 / 16:10 / 20:9 / 21:9 黑边裁切。
    返回 (是否具有真实像素可判, 青绿像素占比)。
    """
    h, w = img.shape[:2]
    vx, vy, vw, vh = _resolve_coop_viewport(img, viewport)
    rx0 = max(0, min(w, vx + int(vw * 0.70)))
    rx1 = max(rx0, min(w, vx + int(vw * 0.875)))
    ry0 = max(0, min(h, vy + int(vh * 0.02)))
    ry1 = max(ry0, min(h, vy + int(vh * 0.13)))
    patch = img[ry0:ry1, rx0:rx1]
    if patch.size == 0 or float(patch.mean()) < 4.0:
        return False, 0.0
    g_c = patch[:, :, 1].astype(np.float32)
    r_c = patch[:, :, 2].astype(np.float32)
    teal_ratio = float(((g_c > 130.0) & (g_c > r_c + 25.0)).mean())
    return True, teal_ratio


def _looks_like_card_header(text: str, matcher: Any) -> bool:
    clean = text.replace(" ", "").strip()
    if not clean:
        return False
    if clean.startswith(("悬赏", "战术", "补给", "精锐")):
        return True
    if matcher is not None:
        try:
            if matcher.match(clean) is not None:
                return True
        except Exception:
            pass
    return False


def _looks_like_card_body(text: str) -> bool:
    clean = text.replace(" ", "").strip()
    return any(tok in clean for tok in ("为自身", "资金", "击倒", "之后", "场上", "干员", "装备时", "生命", "攻击", "防御", "部署"))


def _score_reward_option(
    kind: str,
    col_idx: int,
    joined: str,
    boxes_c: list[Any],
    matcher: Any,
    equip_tiers: dict[str, int],
) -> tuple[str, float]:
    """沿用工作台既有启发式给单张奖励/悬赏卡命名与打分。"""
    score = 10.0
    label = joined[:28] if joined else f"奖励卡#{col_idx + 1}"
    if kind == "tactical_reward":
        if any(k in joined for k in ("最大可部署人数", "部署人数变为", "可部署人数", "装备时销毁", "装备时销")):
            score += 120.0
        if "资金" in joined or "免费" in joined:
            score += 22.0
        if "精锐" in joined or "进阶" in joined:
            score += 35.0
        if matcher is not None:
            for b in boxes_c:
                matched = matcher.match(b.text)
                if matched is not None:
                    cname, ckind = matched
                    label = cname
                    if ckind == "equipment":
                        score += 24.0 * float(equip_tiers.get(cname, 2))
                    else:
                        score += 40.0
                    break
    else:
        m_gold = re.search(r"获得\s*(\d+)\s*资金", joined)
        if m_gold:
            score -= 12.0 * float(int(m_gold.group(1)))
        if "III" in joined or "Ⅲ" in joined:
            score -= 6.0
        elif "II" in joined or "Ⅱ" in joined:
            score -= 2.0
        elif "I" in joined or "Ⅰ" in joined:
            score += 4.0
    return label, score


def cluster_coop_reward_options(
    img: np.ndarray,
    body_boxes: list[Any],
    *,
    kind: str,
    matcher: Any,
    equip_tiers: dict[str, int],
    option_cls: type,
    header_boxes: list[Any] | None = None,
    viewport: tuple[int, int, int, int] | None = None,
) -> CoopRewardClusterResult:
    """
    联机 6 选项悬赏/奖励动态布局识别与置灰/错位保护：
      - 绝不猜测未确认的 6 格固定坐标，所有点击点完全来自观测到的 OCR 框聚类中心；
      - 动态区分 2x3（两行三列）与 1x6（单行六列）及局部缺卡场景；
      - 结合顶部右上角轮次栏（header_boxes + 青绿高亮条）与正文提示执行等待队友门控；
      - 双通道识别已被选走卡片（实机浅灰蒙层+队友头像角标、传统暗灰置灰、文案标识）与重叠/乱码剔除。
    """
    vx, vy, vw, vh = _resolve_coop_viewport(img, viewport)
    eff_vp = (vx, vy, vw, vh)
    confirm_pt: tuple[int, int] | None = None
    confirm_lit = False
    waiting_for_others = False
    header_my_turn = False
    clipped_deploy_label = False
    header_non_turn_text = False
    raw_card_boxes: list[Any] = []
    skipped_reasons: list[str] = []

    for hb in sorted(header_boxes or (), key=lambda x: (x.y, x.x)):
        htxt = str(getattr(hb, "text", "") or "").replace(" ", "").strip()
        if not htxt:
            continue
        if any(tok in htxt for tok in COOP_MY_TURN_TOKENS):
            header_my_turn = True
            continue
        if any(tok in htxt for tok in COOP_WAIT_OTHER_TOKENS):
            waiting_for_others = True
            continue
        if vx + vw * 0.65 <= hb.cx <= vx + vw * 0.89 and hb.cy <= vy + vh * 0.14:
            if not re.fullmatch(r"(\d{1,2}|COUNTDOWN|秒)", htxt, flags=re.IGNORECASE):
                header_non_turn_text = True

    for b in sorted(body_boxes, key=lambda x: (x.y, x.x)):
        txt = str(getattr(b, "text", "") or "").replace(" ", "").strip()
        if not txt:
            continue
        if any(tok in txt for tok in COOP_WAIT_OTHER_TOKENS):
            waiting_for_others = True
            continue
        if is_coop_inline_confirm(txt, b.cy, vh, top=vy) or (b.cy >= vy + vh * 0.62 and _CONFIRM_TEXT_RE.fullmatch(txt)):
            cand_pt = (int(round(b.cx)), int(round(b.cy)))
            if confirm_pt is None or b.cy > confirm_pt[1]:
                confirm_pt = cand_pt
                confirm_lit = _check_button_lit(img, cand_pt, viewport=eff_vp)
            continue
        if txt in _REWARD_SELECTED_STATE_TOKENS:
            continue
        if any(tok in txt for tok in _REWARD_HUD_NOISE_TOKENS):
            # 若「当前选择 / 已选择 / 已选定」与卡片正文粘连在同一 OCR 框中，仅剥离选中态前缀并保留卡片内容
            rem = txt
            for sel_tok in _REWARD_SELECTED_STATE_TOKENS:
                rem = rem.replace(sel_tok, "")
            non_sel_noise = any(
                tok in rem for tok in _REWARD_HUD_NOISE_TOKENS if tok not in _REWARD_SELECTED_STATE_TOKENS
            )
            if (
                rem
                and rem != txt
                and not non_sel_noise
                and (_looks_like_card_header(rem, matcher) or _looks_like_card_body(rem))
            ):
                pass
            else:
                continue
        if b.cx >= vx + vw * 0.92 or b.cx < vx + vw * 0.08 or b.cy < vy + vh * 0.14 or b.cy >= vy + vh * 0.87:
            continue
        # 卡片区在 93% 屏宽截断，背后的「可放置角色」可能只剩两三个字。
        # 只忽略贴着右边界的短残片。不能按出现顺序截前六项，也不能删除正常卡面文案。
        if (txt in ("可放", "可放置", "可放置角", "剩余可放", "剩余可放置")
                and b.x >= vx + .86 * vw and b.x + b.w >= vx + .915 * vw
                and vy + .54 * vh <= b.cy <= vy + .73 * vh):
            clipped_deploy_label = True
            continue
        # 实机队友头像旁的小图标会读成 C/V，卡片下方透出的图标会读成 MVC/TC。
        # 仅排除边栏或底部的微小拉丁字母框，不过滤卡面中的数字、阶数和中文。
        if ((b.cx < vx + vw * 0.115 or b.cy >= vy + vh * 0.80) and b.w <= vw * 0.025
                and b.h <= vh * 0.05 and re.fullmatch(r"[A-Za-z]{1,3}", txt)):
            continue
        if not _VALID_TEXT_RE.search(txt):
            skipped_reasons.append(f"garbage_box:{txt!r}")
            continue
        raw_card_boxes.append(b)

    # 轮选结束的过渡帧仍有完整卡面，但右上角只剩快进符号。
    if not waiting_for_others and not header_my_turn and (header_non_turn_text or clipped_deploy_label):
        has_pixels, teal = _check_coop_top_right_turn_teal(img, viewport=eff_vp)
        if has_pixels and teal < .025:
            waiting_for_others = True

    if waiting_for_others:
        return CoopRewardClusterResult(
            layout="coop_waiting",
            waiting_for_others=True,
            confirm_point=confirm_pt,
            confirm_lit=confirm_lit,
            all_options=[],
            selectable_options=[],
            skipped_reasons=["waiting_for_others"],
        )

    # 上排确认按钮下方仍然是合法的第二排卡片。
    if confirm_pt is not None and confirm_pt[1] >= vy + vh * 0.62:
        cut_y = confirm_pt[1] - max(18, int(round(vh * 0.035)))
        raw_card_boxes = [b for b in raw_card_boxes if b.cy < cut_y]

    if not raw_card_boxes:
        return CoopRewardClusterResult(
            layout="coop_empty",
            waiting_for_others=False,
            confirm_point=confirm_pt,
            confirm_lit=confirm_lit,
            all_options=[],
            selectable_options=[],
            skipped_reasons=skipped_reasons or ["no_card_boxes"],
        )

    # 第一步：合并同一卡片同一文本行内被 OCR 拆开的碎片框（严控水平间隙 <= 0.014vw 避免跨卡粘连）
    line_y_tol = max(12.0, vh * 0.022)
    line_x_gap = max(14.0, vw * 0.014)
    lines: list[_LineBox] = []
    for b in sorted(raw_card_boxes, key=lambda x: (x.cy, x.x)):
        bx0, by0, bx1, by1 = int(b.x), int(b.y), int(b.x + b.w), int(b.y + b.h)
        placed = False
        best_ln: _LineBox | None = None
        best_gap = 1e9
        for ln in lines:
            if abs(b.cy - ln.cy) > line_y_tol:
                continue
            gap_x = max(0, bx0 - ln.x1, ln.x0 - bx1)
            if gap_x <= line_x_gap and gap_x < best_gap:
                best_gap = gap_x
                best_ln = ln
        if best_ln is not None:
            best_ln.boxes.append(b)
            best_ln.boxes.sort(key=lambda item: item.x)
            best_ln.x0 = min(best_ln.x0, bx0)
            best_ln.y0 = min(best_ln.y0, by0)
            best_ln.x1 = max(best_ln.x1, bx1)
            best_ln.y1 = max(best_ln.y1, by1)
            best_ln.text = " ".join(str(item.text).strip() for item in best_ln.boxes).strip()
            placed = True
        if not placed:
            lines.append(_LineBox(boxes=[b], x0=bx0, y0=by0, x1=bx1, y1=by1, text=str(b.text).strip()))

    # 第二步：将同一张卡片内纵向堆叠的标题+描述行聚类为独立卡片，绝不跨行吞并两张上下卡
    max_v_gap = max(44.0, vh * 0.105)
    max_card_h = vh * 0.34
    max_card_w = vw * 0.34
    clusters: list[_CardCluster] = []
    for ln in sorted(lines, key=lambda item: (item.y0, item.x0)):
        best_c: _CardCluster | None = None
        best_score = -1.0
        ln_is_hdr = _looks_like_card_header(ln.text, matcher)
        for c in clusters:
            v_gap = ln.y0 - c.y1
            if v_gap > max_v_gap or v_gap < -max(10.0, vh * 0.025):
                continue
            new_h = max(c.y1, ln.y1) - min(c.y0, ln.y0)
            new_w = max(c.x1, ln.x1) - min(c.x0, ln.x0)
            if new_h > max_card_h or new_w > max_card_w:
                continue
            ov_x = max(0, min(c.x1, ln.x1) - max(c.x0, ln.x0))
            min_w = max(1, min(c.w, ln.w))
            ov_ratio = ov_x / float(min_w)
            x_gap = max(0, ln.x0 - c.x1, c.x0 - ln.x1)
            # 要求水平投影明显重叠（兼容卡片内头像右侧短标题与下方宽描述）
            if ov_ratio < 0.25 and not (x_gap <= vw * 0.010 and abs(ln.cx - c.cx) <= max(c.w, ln.w) * 0.45):
                continue
            # 防上下两排 2x3 卡粘连：若已有卡片正文且新行像另一张卡标题，拒绝合并
            if ln_is_hdr and v_gap >= vh * 0.042 and any(_looks_like_card_body(prev.text) for prev in c.lines):
                continue
            # 防顶部残余提示横幅与第一排卡片标题粘连，留待 >6 容错阶段剔除
            if (
                ln_is_hdr
                and c.cy < vy + vh * 0.19
                and not any(_looks_like_card_header(prev.text, matcher) for prev in c.lines)
                and not any(_looks_like_card_body(prev.text) for prev in c.lines)
                and any(tok in c.joined_text.replace(" ", "") for tok in _TOP_BANNER_NOISE_HINTS)
            ):
                continue
            sc = ov_ratio * 2.0 - (max(0.0, v_gap) / max(1.0, float(vh)))
            if sc > best_score:
                best_score = sc
                best_c = c
        if best_c is not None:
            best_c.add_line(ln)
        else:
            clusters.append(_CardCluster(lines=[ln], x0=ln.x0, y0=ln.y0, x1=ln.x1, y1=ln.y1))

    # 第三步：剔除明显过小/纯乱码或严重重叠错位的聚类
    valid_clusters: list[_CardCluster] = []
    for c in clusters:
        clean_joined = c.joined_text.replace(" ", "").strip()
        if len(clean_joined) < 2 or not _VALID_TEXT_RE.search(clean_joined):
            skipped_reasons.append(f"short_or_garbled:{clean_joined!r}")
            continue
        if c.w > vw * 0.42 or c.h > vh * 0.42:
            skipped_reasons.append(f"oversized_cluster:{clean_joined[:16]!r}")
            continue
        valid_clusters.append(c)

    # 重叠错位检测（IoU > 0.35 判定布局错位，剔除冲突聚类防误点）
    non_overlapping: list[_CardCluster] = []
    overlap_bad: set[int] = set()
    for i in range(len(valid_clusters)):
        bi = (valid_clusters[i].x0, valid_clusters[i].y0, valid_clusters[i].x1, valid_clusters[i].y1)
        for j in range(i + 1, len(valid_clusters)):
            bj = (valid_clusters[j].x0, valid_clusters[j].y0, valid_clusters[j].x1, valid_clusters[j].y1)
            if _rect_iou(bi, bj) > 0.35:
                overlap_bad.add(i)
                overlap_bad.add(j)
                skipped_reasons.append(f"overlap_misaligned:{i},{j}")
    for idx, c in enumerate(valid_clusters):
        if idx not in overlap_bad:
            non_overlapping.append(c)
    valid_clusters = non_overlapping

    if not valid_clusters:
        return CoopRewardClusterResult(
            layout="coop_misaligned",
            waiting_for_others=False,
            confirm_point=confirm_pt,
            confirm_lit=confirm_lit,
            all_options=[],
            selectable_options=[],
            skipped_reasons=skipped_reasons or ["no_valid_clusters"],
        )

    # 第四步：按行归组并按行优先（上->下，左->右）编排索引，自动识别 2x3 / 1x6 / 1x3
    def _group_clusters_to_rows(c_list: list[_CardCluster]) -> tuple[list[list[_CardCluster]], list[_CardCluster]]:
        row_tol_local = max(45.0, vh * 0.14)
        grouped: list[list[_CardCluster]] = []
        for item_c in sorted(c_list, key=lambda item: (item.cy, item.cx)):
            placed_local = False
            for row_g in grouped:
                row_cy = sum(item.cy for item in row_g) / len(row_g)
                if abs(item_c.cy - row_cy) <= row_tol_local:
                    row_g.append(item_c)
                    placed_local = True
                    break
            if not placed_local:
                grouped.append([item_c])
        grouped.sort(key=lambda r: sum(item.cy for item in r) / len(r))
        for row_g in grouped:
            row_g.sort(key=lambda item: item.cx)
        return grouped, [item_c for row_g in grouped for item_c in row_g]

    rows, ordered = _group_clusters_to_rows(valid_clusters)

    if len(ordered) > 6:
        # 容错 1：先剔除明显位于顶部残余横幅区（cy < vy + 0.19vh 且像提示横幅）的噪点簇
        pruned_clusters: list[_CardCluster] = []
        for c in valid_clusters:
            clean_c = c.joined_text.replace(" ", "").strip()
            is_top_banner_zone = c.cy < vy + vh * 0.19
            is_card_hdr = _looks_like_card_header(clean_c, matcher)
            is_card_body = _looks_like_card_body(clean_c)
            looks_banner = any(tok in clean_c for tok in _TOP_BANNER_NOISE_HINTS) or (
                not is_card_hdr and not is_card_body
            )
            if is_top_banner_zone and not is_card_hdr and looks_banner:
                skipped_reasons.append(f"top_banner_pruned:{clean_c[:20]!r}")
                continue
            pruned_clusters.append(c)
        if len(pruned_clusters) < len(valid_clusters):
            valid_clusters = pruned_clusters
            rows, ordered = _group_clusters_to_rows(valid_clusters)

    if len(ordered) > 6:
        # 容错 2：对同一卡片内因换行间距略大拆开的相邻碎片簇做受限合并（满足宽高上限与水平重叠）
        merge_max_v_gap = max(76.0, vh * 0.175)
        merged_clusters = list(valid_clusters)
        while len(merged_clusters) > 6:
            best_pair: tuple[float, float, int, int] | None = None
            for i in range(len(merged_clusters)):
                for j in range(i + 1, len(merged_clusters)):
                    ca, cb = merged_clusters[i], merged_clusters[j]
                    top_c, bot_c = (ca, cb) if ca.y0 <= cb.y0 else (cb, ca)
                    v_gap = bot_c.y0 - top_c.y1
                    if v_gap > merge_max_v_gap or v_gap < -max(10.0, vh * 0.025):
                        continue
                    new_h = max(top_c.y1, bot_c.y1) - min(top_c.y0, bot_c.y0)
                    new_w = max(top_c.x1, bot_c.x1) - min(top_c.x0, bot_c.x0)
                    if new_h > max_card_h or new_w > max_card_w:
                        continue
                    ov_x = max(0, min(top_c.x1, bot_c.x1) - max(top_c.x0, bot_c.x0))
                    min_w = max(1, min(top_c.w, bot_c.w))
                    ov_ratio = ov_x / float(min_w)
                    if ov_ratio < 0.25:
                        continue
                    # 严防 2x3 上下两张完整卡片被错误合并
                    bot_first_is_hdr = bool(bot_c.lines) and _looks_like_card_header(bot_c.lines[0].text, matcher)
                    top_has_body = any(_looks_like_card_body(ln.text) for ln in top_c.lines)
                    if bot_first_is_hdr and top_has_body:
                        continue
                    cand_key = (float(max(0.0, v_gap)), -ov_ratio)
                    if best_pair is None or cand_key < (best_pair[0], best_pair[1]):
                        best_pair = (cand_key[0], cand_key[1], i, j)
            if best_pair is None:
                break
            _, _, idx_a, idx_b = best_pair
            ca, cb = merged_clusters[idx_a], merged_clusters[idx_b]
            top_c, bot_c = (ca, cb) if ca.y0 <= cb.y0 else (cb, ca)
            skipped_reasons.append(f"fragment_merged:{top_c.joined_text[:12]!r}+{bot_c.joined_text[:12]!r}")
            for ln in bot_c.lines:
                top_c.add_line(ln)
            merged_clusters.pop(idx_b)
            if top_c is cb:
                merged_clusters[idx_a] = top_c
        valid_clusters = merged_clusters
        rows, ordered = _group_clusters_to_rows(valid_clusters)

    if len(ordered) > 6:
        # 超过 6 个聚类说明存在非卡片误检或布局异常，仅拒绝异常而非盲选
        detail_desc = ",".join(f"{c.joined_text[:10]}@({int(c.cx)},{int(c.cy)})" for c in ordered[:8])
        return CoopRewardClusterResult(
            layout="coop_misaligned",
            waiting_for_others=False,
            confirm_point=confirm_pt,
            confirm_lit=confirm_lit,
            all_options=[],
            selectable_options=[],
            skipped_reasons=skipped_reasons
            + [f"too_many_clusters:{len(ordered)}", f"too_many_clusters_detail:{detail_desc}"],
        )

    if len(rows) >= 2:
        layout = "coop_2x3" if (len(rows) == 2 and all(len(r) <= 3 for r in rows)) else "coop_multi_row"
    elif len(ordered) >= 4:
        layout = "coop_1x6"
    else:
        layout = "coop_1x3"

    # 第五步：双通道置灰/已被选走保护（文案标识 + 实机浅灰蒙层/队友头像角标 + 暗灰置灰对比）
    visual_stats = [
        _sample_card_coop_visual_stats(img, (c.x0, c.y0, c.x1, c.y1), viewport=eff_vp)
        for c in ordered
    ]
    light_taken_flags: list[str] = []
    for st in visual_stats:
        _p90, _mean, _sat_hi, med_v, lgray, avatar_col, _bright = st
        if lgray >= 0.42 and med_v >= 100.0:
            tag = (
                f"visual_taken_avatar(med={med_v:.0f},lgray={lgray:.2f},avatar={avatar_col:.2f})"
                if avatar_col >= 0.045
                else f"visual_taken_light_gray(med={med_v:.0f},lgray={lgray:.2f})"
            )
            light_taken_flags.append(tag)
        elif lgray >= 0.35 and med_v >= 95.0 and avatar_col >= 0.045:
            light_taken_flags.append(
                f"visual_taken_avatar(med={med_v:.0f},lgray={lgray:.2f},avatar={avatar_col:.2f})"
            )
        else:
            light_taken_flags.append("")

    # 计算同屏活跃卡亮度基准时必须剔除已被浅灰蒙层覆盖的占坑卡，防反相误伤正常深色卡
    non_light_stats = [st for st, flag in zip(visual_stats, light_taken_flags) if not flag]
    ref_p90 = max((st[0] for st in non_light_stats), default=0.0)
    ref_mean = max((st[1] for st in non_light_stats), default=0.0)
    has_bright_reference = ref_p90 >= 145.0

    all_options: list[Any] = []
    selectable_options: list[Any] = []
    for col_idx, (c, vstat, light_flag) in enumerate(zip(ordered, visual_stats, light_taken_flags)):
        joined = c.joined_text
        clean_joined = joined.replace(" ", "")
        available = True
        unavailable_reason = ""
        if any(tok in clean_joined for tok in COOP_REWARD_TAKEN_TOKENS):
            available = False
            unavailable_reason = "text_taken"
        elif light_flag:
            available = False
            unavailable_reason = light_flag
        else:
            p90_v, mean_v, sat_hi, _med_v, _lgray, _avatar, bright = vstat
            # 整屏置灰时没有活跃卡可供比较。深色底上仍有亮字或彩色词条时，不能只凭底色判灰。
            dim_without_highlights = p90_v < 145.0 and sat_hi < 0.01 and bright < 0.005
            dim_by_comparison = has_bright_reference and p90_v <= ref_p90 * 0.62 and mean_v <= ref_mean * 0.72
            if dim_without_highlights or dim_by_comparison:
                available = False
                unavailable_reason = f"visual_grayed(p90={p90_v:.0f}/{ref_p90:.0f},mean={mean_v:.0f}/{ref_mean:.0f})"

        tap_pt = (int(round(c.cx)), int(round(c.cy)))
        label, score = _score_reward_option(kind, col_idx, joined, c.all_boxes, matcher, equip_tiers)
        opt = option_cls(
            col_idx=col_idx,
            label=label,
            tap_point=tap_pt,
            score=score,
            raw_text=joined,
            available=available,
            unavailable_reason=unavailable_reason,
            layout=layout,
            bbox=(c.x0, c.y0, c.x1, c.y1),
        )
        all_options.append(opt)
        if available:
            selectable_options.append(opt)
        else:
            skipped_reasons.append(f"card#{col_idx + 1}:{unavailable_reason}")

    selectable_options.sort(key=lambda o: o.score, reverse=True)
    return CoopRewardClusterResult(
        layout=layout,
        waiting_for_others=False,
        confirm_point=confirm_pt,
        confirm_lit=confirm_lit,
        all_options=all_options,
        selectable_options=selectable_options,
        skipped_reasons=skipped_reasons,
    )


def _norm_option_label(opt: Any) -> str:
    """提取联机悬赏/奖励候选项用于跨帧核对的归一化文案（不依赖易变的单帧稠密 col_idx）。"""
    label = str(getattr(opt, "label", "") or "").strip()
    raw = str(getattr(opt, "raw_text", "") or "").strip()
    text = label if (label and not label.startswith("奖励卡#")) else raw
    return re.sub(r"[\s·•・.\-_—:：,，、。!！?？()（）【】\[\]]+", "", text).lower()


def _option_spatial_score(
    a: Any,
    b: Any,
    *,
    frame_size: tuple[int, int] = (1280, 720),
    viewport: tuple[int, int, int, int] | None = None,
) -> float:
    """
    计算两帧联机候选卡片的空间重合分（>=0 表示命中同一物理槽位，<0 表示非同一物理槽位）：
      - 优先比较 bbox IoU 或 tap_point 落入对方 bbox；
      - 无 bbox 时按相对视口宽高的中心距判断（|dx| <= 0.10vw 且 |dy| <= 0.14vh），免疫置灰卡漏识造成的 col_idx 偏移。
    """
    w, h = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    if viewport is not None and len(viewport) == 4:
        vw, vh = max(1, int(viewport[2])), max(1, int(viewport[3]))
    else:
        vw, vh = w, h

    box_a = getattr(a, "bbox", None)
    box_b = getattr(b, "bbox", None)
    pt_a = getattr(a, "tap_point", None)
    pt_b = getattr(b, "tap_point", None)

    if box_a is not None and box_b is not None and len(box_a) == 4 and len(box_b) == 4:
        iou = _rect_iou(tuple(int(v) for v in box_a), tuple(int(v) for v in box_b))
        if iou >= 0.15:
            return 1.0 + iou
        # 卡片单行文案重读波动时可能 bbox 变矮但中心仍落在对方框内
        if pt_a is not None and box_b[0] <= pt_a[0] <= box_b[2] and box_b[1] <= pt_a[1] <= box_b[3]:
            return 0.90
        if pt_b is not None and box_a[0] <= pt_b[0] <= box_a[2] and box_a[1] <= pt_b[1] <= box_a[3]:
            return 0.90

    if pt_a is not None and pt_b is not None:
        dx = abs(float(pt_a[0]) - float(pt_b[0])) / float(vw)
        dy = abs(float(pt_a[1]) - float(pt_b[1])) / float(vh)
        if dx <= 0.10 and dy <= 0.14:
            return max(0.0, 0.85 - (dx * 4.0 + dy * 3.0))
    return -1.0


def coop_option_spatial_key(
    option: Any,
    *,
    frame_size: tuple[int, int] = (1280, 720),
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, str]:
    """生成跨帧稳定的联机卡片空间槽位键 (row_bin, col_bin, norm_label)，避免依赖易变的 col_idx。"""
    w, h = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    if viewport is not None and len(viewport) == 4:
        vx, vy, vw, vh = int(viewport[0]), int(viewport[1]), max(1, int(viewport[2])), max(1, int(viewport[3]))
    else:
        vx, vy, vw, vh = 0, 0, w, h
    pt = getattr(option, "tap_point", None)
    if pt is not None and len(pt) >= 2:
        nx = max(0.0, min(1.0, (float(pt[0]) - vx) / float(vw)))
        ny = max(0.0, min(1.0, (float(pt[1]) - vy) / float(vh)))
        col_bin = int(round(nx * 12.0))
        row_bin = int(round(ny * 6.0))
    else:
        col_bin = -1
        row_bin = -1
    return (row_bin, col_bin, _norm_option_label(option))


def match_coop_reward_option(
    target: Any,
    candidates: list[Any] | tuple[Any, ...],
    *,
    frame_size: tuple[int, int] = (1280, 720),
    viewport: tuple[int, int, int, int] | None = None,
    require_available: bool = True,
) -> Any | None:
    """
    在后续帧的候选卡片中按空间坐标重合（bbox/tap_point）+ 文本标签匹配与 `target` 相同的物理卡，
    彻底消除前排置灰卡漏识引发的 `col_idx` 错位点错卡问题。
    """
    import difflib

    target_lbl = _norm_option_label(target)
    best_opt: Any | None = None
    best_score = -1.0
    for cand in candidates or ():
        if require_available and not getattr(cand, "available", True):
            continue
        sp_score = _option_spatial_score(target, cand, frame_size=frame_size, viewport=viewport)
        if sp_score < 0.0:
            continue
        cand_lbl = _norm_option_label(cand)
        text_bonus = 0.0
        if target_lbl and cand_lbl:
            if target_lbl == cand_lbl:
                text_bonus = 0.60
            elif target_lbl in cand_lbl or cand_lbl in target_lbl:
                text_bonus = 0.40
            else:
                sim = difflib.SequenceMatcher(None, target_lbl, cand_lbl).ratio()
                if sim >= 0.45:
                    text_bonus = 0.35 * sim
                elif sp_score < 1.15:
                    # 空间重合不够高且文案明显不同，防跨卡错配
                    continue
        total = sp_score + text_bonus
        if total > best_score:
            best_score = total
            best_opt = cand
    return best_opt


def is_coop_option_excluded(
    option: Any,
    excluded_options: list[Any] | tuple[Any, ...] | set[Any],
    *,
    frame_size: tuple[int, int] = (1280, 720),
    viewport: tuple[int, int, int, int] | None = None,
) -> bool:
    """判断候选项是否命中已排除列表（支持直接传入历史 Option 对象或空间键，绝不因 col_idx 偏移误排邻卡）。"""
    if not excluded_options:
        return False
    opt_key = coop_option_spatial_key(option, frame_size=frame_size, viewport=viewport)
    for item in excluded_options:
        if isinstance(item, tuple) and len(item) == 3:
            if item == opt_key:
                return True
            continue
        if match_coop_reward_option(
            item,
            [option],
            frame_size=frame_size,
            viewport=viewport,
            require_available=False,
        ) is not None:
            return True
    return False
