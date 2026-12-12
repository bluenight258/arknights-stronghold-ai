"""
===============================================================================
StrongholdMAA — MaaFramework / MFAAvalonia 标准 Python Agent 入口（agent/main.py）
===============================================================================
直接由 MFAAvalonia 根据 interface.json 自动拉起并通过 Socket IPC 通信：
  - 注册自定义识别 Stronghold_CheckRestPhase（检测是否进入卫戍休整期）
  - 注册自定义动作 Stronghold_ExecuteRestTurn（调用 ONNX 小模型/老师 + 原生 MAA 触控完成整回合）
  - 注册自定义动作 Stronghold_ScreenSelfCheck（一键画面自检，不产生任何触控）

也支持命令行独立冒烟自检：
  python -X utf8 agent/main.py --self-test
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import threading
import time
import traceback
from functools import wraps
from pathlib import Path
from typing import Any, Callable

# 允许直接作为脚本运行（MFAAvalonia 调用 python agent/main.py <sock_id>）
_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from agent.actions import NativeMaaActions
from agent.runtime import control_lock, debug_dir as runtime_debug_dir, live_task_running, write_control
from agent.geometry import StrongholdGeometry
from agent.onnx_brain import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    DEFAULT_AVOID_COVENANTS,
    OnnxStrongholdBrain,
    resolve_data_dir,
)
from agent.strategy_preferences import opening_preferences
from agent.preset_store import (
    PRIORITY_DEPLOY_BONUS,
    RESERVE_DEPLOY_BONUS,
    PresetStoreReader,
)
from agent.vision import (
    BenchSlotReading,
    DetailPanelReading,
    EquipSlotReading,
    ShopChangeDetector,
    ShopSlotReading,
    StrongholdVision,
)


def _is_pid_alive(pid: int) -> bool:
    """安全探测进程是否存活（Windows 使用 OpenProcess+GetExitCodeProcess，严禁 os.kill(pid, 0) 误发 CTRL_C_EVENT！）。"""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                # ERROR_ACCESS_DENIED (5) 表示进程存在但无权打开
                return ctypes.get_last_error() == 5
            try:
                exit_code = wintypes.DWORD()
                if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _safe_print(msg: str) -> None:
    """安全输出日志：即使父进程终端管道已关闭（BrokenPipeError），也绝不中断实机动作。"""
    try:
        print(msg, flush=True)
    except OSError:
        pass


def run_custom_action_safely(action_label: str, fn: Callable[[], Any]) -> bool:
    """安全执行 MaaFramework 自定义动作，捕获异常并打印完整堆栈，避免逃逸到 ctypes 回调。"""
    try:
        fn()
    except Exception as exc:
        _safe_print(f"[StrongholdMAA 动作异常] {action_label}: {exc}\n{traceback.format_exc()}")
    return True


def cleanup_debug_cache(
    debug_dir: Path | None = None,
    *,
    max_bak_logs: int = 1,
    max_diag_images: int = 8,
    max_log_mb: float = 30.0,
    clear_all: bool = False,
    remove_pycache: bool = False,
    workspace_dir: Path | None = None,
) -> dict[str, Any]:
    """
    清理 MaaFramework 轮转日志、过时报错截图与编译缓存，防止长时间托管占满磁盘。
      - 永远保护 manual_control.json（用户手动纠正设置）；
      - 自动限额模式（clear_all=False）保留最新 1 份不超限 .bak.log、每类最新 8 张诊断截图及实时预览/状态文件；
      - 手动深度模式（clear_all=True）清空全部 .bak.log、报错与标定截图，并按需清理项目 __pycache__。
    """
    dbg = debug_dir or (runtime_debug_dir())
    removed_cnt = 0
    freed_bytes = 0

    def _safe_mtime(p: Path) -> float:
        try:
            return float(p.stat().st_mtime)
        except OSError:
            return 0.0

    def _try_unlink(p: Path, *, truncate_fallback: bool = False) -> None:
        nonlocal removed_cnt, freed_bytes
        try:
            if not p.is_file():
                return
            sz = int(p.stat().st_size)
            p.unlink()
            removed_cnt += 1
            freed_bytes += sz
        except OSError:
            if not truncate_fallback:
                return
            # Windows 下 MaaFramework 当前进程或运行中任务会持有 maafw.log 句柄导致 unlink 报 WinError 32；
            # 改为 r+b 原地 truncate(0) 可在不中断任务的情况下立刻释放上百 MB 日志占用！
            try:
                sz = int(p.stat().st_size)
                if sz <= 0:
                    return
                with open(p, "r+b") as fh:
                    fh.truncate(0)
                new_sz = int(p.stat().st_size)
                delta = max(0, sz - new_sz)
                if delta > 0:
                    removed_cnt += 1
                    freed_bytes += delta
            except OSError:
                pass

    if dbg.is_dir():
        max_bytes = max(0, int(float(max_log_mb) * 1024 * 1024))
        protected_names = {"manual_control.json", "memory_override.json"}
        if not clear_all:
            protected_names.update({"last_self_check.png", "ai_memory_state.json", "run_live.pid"})

        # 1) 清理残留临时文件（*.tmp*）
        for p in list(dbg.rglob("*")):
            if p.is_file() and ".tmp" in p.name.lower() and p.name not in protected_names:
                _try_unlink(p)

        # 2) 清理 maafw.bak.*.log（支持被占用时原地截断兜底）
        bak_logs = sorted(dbg.glob("maafw.bak.*.log"), key=_safe_mtime, reverse=True)
        kept_baks = 0
        for fp in bak_logs:
            if clear_all:
                _try_unlink(fp, truncate_fallback=True)
                continue
            try:
                sz = int(fp.stat().st_size)
            except OSError:
                continue
            if kept_baks < max(0, int(max_bak_logs)) and sz <= max_bytes:
                kept_baks += 1
            else:
                _try_unlink(fp, truncate_fallback=True)

        # 3) 清理主日志 maafw.log（超限或深度清理时优先删除，被句柄占用时自动原地 truncate(0) 释放空间！）
        main_log = dbg / "maafw.log"
        if main_log.is_file() and not live_task_running(dbg):
            try:
                if clear_all or int(main_log.stat().st_size) > max_bytes:
                    _try_unlink(main_log, truncate_fallback=True)
            except OSError:
                pass

        # 4) 清理报错截图与诊断截图
        on_err_dir = dbg / "on_error"
        if on_err_dir.is_dir():
            err_imgs = sorted(on_err_dir.glob("*.png"), key=_safe_mtime, reverse=True)
            targets = err_imgs if clear_all else err_imgs[max(0, int(max_diag_images)) :]
            for fp in targets:
                _try_unlink(fp)
            if clear_all:
                try:
                    if not any(on_err_dir.iterdir()):
                        on_err_dir.rmdir()
                except OSError:
                    pass

        for pat in ("equip_calib_*.png", "strategy_page_*.png", "flow_stuck_*.png"):
            diag_imgs = sorted(dbg.glob(pat), key=_safe_mtime, reverse=True)
            targets = diag_imgs if clear_all else diag_imgs[max(0, int(max_diag_images)) :]
            for fp in targets:
                _try_unlink(fp)

        # 5) 深度清理闲置 PID 文件（若进程不在运行则清理）
        if clear_all:
            pid_file = dbg / "run_live.pid"
            if pid_file.is_file():
                pid_alive = False
                try:
                    pid_val = int(pid_file.read_text(encoding="utf-8").strip())
                    if pid_val > 0 and pid_val != os.getpid():
                        pid_alive = _is_pid_alive(pid_val)
                except Exception:
                    pid_alive = False
                if not pid_alive:
                    _try_unlink(pid_file)

    # 6) 清理核心 Python 模块编译缓存（__pycache__ / .pytest_cache）
    if remove_pycache:
        ws = workspace_dir or _PROJECT_DIR.parent
        for sub in ("stronghold_maa", "stronghold_rl_ai"):
            sub_dir = ws / sub
            if not sub_dir.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(sub_dir, topdown=False):
                dp = Path(dirpath)
                if dp.name in ("__pycache__", ".pytest_cache"):
                    for fn in filenames:
                        _try_unlink(dp / fn)
                    try:
                        dp.rmdir()
                    except OSError:
                        pass

    rem_bytes = 0
    if dbg.is_dir():
        for p in dbg.rglob("*"):
            try:
                if p.is_file():
                    rem_bytes += int(p.stat().st_size)
            except OSError:
                pass

    return {
        "removed_files": removed_cnt,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "remaining_mb": round(rem_bytes / (1024 * 1024), 2),
    }


# 阵营绝活专精 ONNX 命名映射（保留既有 5 阵营兼容 M4 更新 MODEL_DISPLAY_CATALOG 前的校验）
SPECIALIST_MODEL_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus_v7_grid.onnx", "ursus_dream6.onnx", "ursus.onnx", "乌萨斯.onnx")),
    ("萨尔贡", ("sargon_v7_grid.onnx", "萨尔贡.onnx")),
    ("卡西米尔", ("kazimierz_v7_grid.onnx", "卡西米尔.onnx")),
    ("谢拉格", ("kjerag_v7_grid.onnx", "谢拉格.onnx")),
    ("莱塔尼亚", ("leithanien_v7_grid.onnx", "莱塔尼亚.onnx")),
)

# 2.8.01 全十阵营 V7 专精模型路由表（优先 *_v7_2801.onnx，再回退 *_v7_grid.onnx 与历史命名）
EXTENDED_SPECIALIST_MODEL_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus_v7_2801.onnx", "ursus_v7_grid.onnx", "ursus_dream6.onnx", "ursus.onnx", "乌萨斯.onnx")),
    ("萨尔贡", ("sargon_v7_2801.onnx", "sargon_v7_grid.onnx", "sargon.onnx", "萨尔贡.onnx")),
    ("卡西米尔", ("kazimierz_v7_2801.onnx", "kazimierz_v7_grid.onnx", "kazimierz.onnx", "卡西米尔.onnx")),
    ("谢拉格", ("kjerag_v7_2801.onnx", "kjerag_v7_grid.onnx", "kjerag.onnx", "谢拉格.onnx")),
    ("莱塔尼亚", ("leithanien_v7_2801.onnx", "leithanien_v7_grid.onnx", "leithanien.onnx", "莱塔尼亚.onnx")),
    ("炎", ("yan_v7_2801.onnx", "yan_v7_grid.onnx", "yan.onnx", "炎.onnx")),
    ("伊比利亚", ("iberia_v7_2801.onnx", "iberia_v7_grid.onnx", "iberia.onnx", "伊比利亚.onnx")),
    ("阿戈尔", ("aegir_v7_2801.onnx", "aegir_v7_grid.onnx", "aegir.onnx", "阿戈尔.onnx")),
    ("维多利亚", ("victoria_v7_2801.onnx", "victoria_v7_grid.onnx", "victoria.onnx", "维多利亚.onnx")),
    ("叙拉古", ("siracusa_v7_2801.onnx", "siracusa_v7_grid.onnx", "siracusa.onnx", "叙拉古.onnx")),
)

_MODEL_FACTION_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus", "乌萨斯")),
    ("萨尔贡", ("sargon", "萨尔贡")),
    ("卡西米尔", ("kazimierz", "卡西米尔")),
    ("谢拉格", ("kjerag", "谢拉格")),
    ("莱塔尼亚", ("leithanien", "莱塔尼亚")),
    ("炎", ("yan", "炎")),
    ("伊比利亚", ("iberia", "伊比利亚")),
    ("阿戈尔", ("aegir", "阿戈尔")),
    ("维多利亚", ("victoria", "维多利亚")),
    ("叙拉古", ("siracusa", "叙拉古")),
)

ACTIVE_STRATEGY_DISPLAY: dict[str, str] = {
    "band_closeout": "打包速递(拜松)",
    "band_kjerag2": "不融信念(耶拉)",
    "band_clementia": "崇高牺牲(克莱门莎)",
}

# 6 阶『变形同构体』搭配另一件装备赋予额外盟约的官方对照表（注意：单独佩戴以下装备无任何转职效果，必须同穿『变形同构体』才激活！）
ISOMORPH_EQUIP_NAME = "变形同构体"
TRANSFORM_EQUIP_TO_COVENANT: dict[str, str] = {
    # 10 大赛季核心盟约搭档装备
    "谢拉格不融冰": "谢拉格",
    "炎国短刀": "炎",
    "萨尔贡浓茶": "萨尔贡",
    "卡西米尔竞技旗": "卡西米尔",
    "叙拉古正装": "叙拉古",
    "乌萨斯呼吸器": "乌萨斯",
    "伊比利亚骨刺刀": "伊比利亚",
    "莱塔尼亚小鼓": "莱塔尼亚",
    "阿戈尔重刃": "阿戈尔",
    "维式重锤": "维多利亚",
    "灼燃维式重锤": "维多利亚",
    "坚固维式重锤": "维多利亚",
    "加速维式重锤": "维多利亚",
    "战栗维式重锤": "维多利亚",
    "电流维式重锤": "维多利亚",
    "终极维式重锤": "维多利亚",
    # 常规附加盟约搭档装备
    "坚守盾牌": "坚守",
    "奥术法阵": "奥术",
    "迅捷作战粮": "迅捷",
    "不屈弹射器": "不屈",
    "精准狙击镜": "精准",
    "突袭手雷": "突袭",
    "聚合急救箱": "聚合",
    "灵巧涡轮手套": "灵巧",
}

# 『谢拉格不融冰』无变形同构体时的优质高频/范围/技能驾驶员（叠寒冷 -> 两层转冻结 -> 叠层与增伤）
KJERAG_ICE_DRIVER_OPS: frozenset[str] = frozenset(
    {"灵知", "凛御银灰", "银灰", "圣聆初雪", "初雪", "锏", "耶拉", "雪猎"}
)

# 谢拉格专精开局推荐策略（2.8.01 优先耶拉『不融信念 band_kjerag2』召唤不眠雪山；band_kjerag 为纯经济策略）
KJERAG_SNOW_GIANT_STRATEGIES: tuple[str, ...] = (
    "band_kjerag2",
    "band_amedic",
    "band_amiya",
    "band_bonus",
    "band_weakness",
    "band_ioleta",
    "band_pith",
    "band_cannot",
)


class _AutoInputStopped(Exception):
    """暂停、手动接管或已离开休整期，不得继续模拟后续动作。"""


def _guarded_action(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except _AutoInputStopped as exc:
            _safe_print(f"[已中断] {exc}")
            return {"reason": str(exc), "clicked": False, "picked": None,
                    "actions": [], "gestures": 0}
    return run


class StrongholdAgentController:
    """将识别、ONNX 大脑与原生 MAA 触控串联的纯 Python 核心调度器（与 MaaFramework 解耦，便于单测）。"""

    DEFAULT_MANUAL_CONTROL: dict[str, Any] = {
        "paused": False,
        "pause_before_ready": False,
        "auto_equip": True,
        "auto_pick_reward": True,
        "auto_pick_strategy": True,
        "click_inspect_uncertain": True,
        "equip_priority_ops": [],
        "pending_commands": [],
    }
    # 开局策略选择页 8 个网格探针点与开局/结算各步兜底点击坐标（1280x720 基准）
    FLOW_STRATEGY_CELLS = (
        (1000, 387),
        (860, 387),
        (720, 387),
        (580, 387),
        (1000, 250),
        (860, 250),
        (720, 250),
        (580, 250),
    )
    FLOW_FALLBACK_TAPS = {
        "settlement": (1111, 655),
        "reconnect": (1135, 660),
        "enter_quick": (790, 634),
        "start_sim": (1048, 636),
        "confirm_info": (1084, 650),
    }
    # 首领终局波次（出怪表中 R14–R15 出现 BOSS）自动切换全员前压阵型
    BOSS_ROUNDS = frozenset({14, 15})

    def __init__(
        self,
        data_dir: Path | None = None,
        preview_path: Path | None = None,
        control_path: Path | None = None,
        state_path: Path | None = None,
        override_path: Path | None = None,
        preset_path: Path | None = None,
    ):
        self.data_dir = data_dir or resolve_data_dir()
        self._preview_path: Path = preview_path or (runtime_debug_dir() / "last_self_check.png")
        self._state_path: Path = state_path or (
            (preview_path.parent / "ai_memory_state.json")
            if preview_path is not None
            else (runtime_debug_dir() / "ai_memory_state.json")
        )
        self._control_path: Path = control_path or (
            (preview_path.parent / "manual_control.json")
            if preview_path is not None
            else (runtime_debug_dir() / "manual_control.json")
        )
        self._override_path: Path = override_path or (self._state_path.parent / "memory_override.json")
        self._preset_path: Path = preset_path or (
            (self._state_path.parent.parent / "presets" / "custom_presets.json")
            if any(x is not None for x in (preview_path, control_path, state_path, override_path))
            else (_PROJECT_DIR / "presets" / "custom_presets.json")
        )
        self._roi_path: Path = (
            (self._preset_path.parent / "roi_overrides.json")
            if any(x is not None for x in (preview_path, control_path, state_path, override_path, preset_path))
            else (_PROJECT_DIR / "presets" / "roi_overrides.json")
        )
        self.geo = StrongholdGeometry(self.data_dir, roi_config_path=self._roi_path)
        self.vision = StrongholdVision(self.geo, self.data_dir)
        self._brains: dict[tuple[str, str, str], OnnxStrongholdBrain] = {}
        self._active_brain: OnnxStrongholdBrain | None = None
        self.match_banned_core: set[str] = set()
        self.match_banned_add: set[str] = set()
        self.match_strategy_id: str | None = None
        self._unavailable_strategies: set[str] = set()
        self.match_map_id: str | None = None
        self._manual_map_id: str | None = None
        self._map_vote_counts: dict[str, int] = {}
        self.match_layers: dict[str, int] = {}
        self.avoid_covenants: set[str] = set(DEFAULT_AVOID_COVENANTS)
        # 追踪实机买进整备区的真实槽位（利用 find_hand_change_slot 定位，避免盲拖 0,1,2 串位）
        self.live_bench_slots: list[tuple[int, str]] = []
        self.live_bench_meta: dict[int, dict[str, Any]] = {}
        # 追踪待部署区与棋盘上的干员召唤物（如鸿雪「“打字机”」、凯瑟琳防护单元等：不可售出换钱、免费独立部署不占干员人口，但占据格子）
        self.live_bench_summon_slots: dict[int, dict[str, Any]] = {}
        self.summon_board_cells: dict[tuple[int, int], str] = {}
        # 跨回合记住本局已成功落子的棋盘格及对应干员名与详细元数据（用于精准避让占位、满员换人与近远程地形匹配！）
        self.occupied_board_cells: set[tuple[int, int]] = set()
        # 实机地形自学习：按近战/远程分别记录本局确认弹回的障碍/非法格（新局或换图自动清空，防重复撞箱）
        self._match_blocked_melee_cells: set[tuple[int, int]] = set()
        self._match_blocked_ranged_cells: set[tuple[int, int]] = set()
        self.board_unit_records: dict[tuple[int, int], str] = {}
        self.board_unit_meta: dict[tuple[int, int], dict[str, Any]] = {}
        self._board_empty_fail_rounds: dict[tuple[int, int], set[int]] = {}
        # 追踪本回合/上回合实际操作过的棋盘格（部署/换人/撤移/前压/三合），回合末点格回核干员名防账本漂移
        self._pending_board_verify: dict[tuple[int, int], dict[str, Any]] = {}
        self._last_board_verify_summary: dict[str, Any] | None = None
        self._last_verify_issues: dict[str, Any] = {}
        self._last_board_repair_summary: dict[str, Any] | None = None
        self._board_repair_done_round: int | None = None
        self.unit_equipped_items: dict[str, list[str]] = {}
        self._swaps_done_by_round: dict[int, int] = {}
        self._last_turn_round: int = 0
        self._last_observed_ocr_round: int = 0
        self._preset_reader = PresetStoreReader(self._preset_path)
        self._last_preview_ts: float = 0.0
        self._last_state_dump_ts: float = 0.0
        self._last_wait_log_ts: float = 0.0
        self._last_pause_log_ts: float = 0.0
        self._skip_shop_requested: bool = False
        self._inspected_equip_cache: dict[int, DetailPanelReading] = {}
        self._inspected_shop_sig: tuple[Any, ...] | None = None
        self._shop_inspect_cache: dict[int, tuple[ShopSlotReading | None, str]] = {}
        self._shop_inspect_status: dict[int, str] = {}
        self._equip_inspect_status: dict[int, str] = {}
        self._last_equip_readings: list[EquipSlotReading] = []
        self._last_equip_readings_expanded: bool | None = None
        self._last_bench_readings: list[BenchSlotReading] = []
        self._inspected_board_sig: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._pending_brain_override: dict[str, Any] | None = None
        self._override_locked_fields: set[str] = set()
        self._override_round: int | None = None
        self._override_ocr_round: int | None = None
        self._ban_hit_once: bool = False
        self._match_settled: bool = False
        self._bounty_selected_at = 0.0
        self._matches_finished: int = 0
        self._match_results: list[str] = []
        self._flow_last_step: str = ""
        self._flow_repeat: int = 0
        self._strategy_attempts: int = 0
        self._boss_push_done_round: int | None = None
        self._closeout_used_round: int = 0
        self._closeout_cost: int = 9
        self._closeout_cost_settled_round: int = 0
        self._last_live_state: Any = None
        self._last_detected_bench_occ: list[int] = []
        self._last_detected_equip_occ: list[int] = []
        self._last_planned_units: tuple[Any, ...] = ()
        self._last_posture: str = "blue_turtle"
        self._last_rem_deploy_corrected: int | None = None
        self._last_phase_tag: str = "待机"
        self._last_strategy_cands: list[str] = []
        self._last_reward_info: dict[str, Any] | None = None

    @staticmethod
    def _normalize_brain_mode(mode: Any) -> str:
        raw = str(mode or "onnx").strip().lower()
        if raw in ("rule", "teacher"):
            return "rule"
        return "onnx"

    @staticmethod
    def _default_shop_card_cost(
        op_spec: Any = None,
        eq_spec: Any = None,
        kind: str = "auto",
    ) -> int | None:
        """按影子环境与官方阶数规则推算商店默认购价（避免直接访问 Spec 上不存在的 .price）。"""
        from env import EQ_PRICE_BY_TIER, OP_PRICE_BY_TIER, SPECIAL_ONE_GOLD_OPS

        kd = str(kind or "auto").strip().lower()
        if kd == "equipment" or (kd != "operator" and op_spec is None and eq_spec is not None):
            if eq_spec is not None:
                raw_eq_price = int(getattr(eq_spec, "price", 0) or 0)
                if raw_eq_price > 0:
                    return raw_eq_price
                tier = int(getattr(eq_spec, "tier", 1) or 1)
                return int(EQ_PRICE_BY_TIER.get(tier, tier))
        if op_spec is not None:
            if str(getattr(op_spec, "name", "")) in SPECIAL_ONE_GOLD_OPS:
                return 1
            tier = int(getattr(op_spec, "tier", 1) or 1)
            return int(OP_PRICE_BY_TIER.get(tier, 3))
        if eq_spec is not None:
            raw_eq_price = int(getattr(eq_spec, "price", 0) or 0)
            if raw_eq_price > 0:
                return raw_eq_price
            tier = int(getattr(eq_spec, "tier", 1) or 1)
            return int(EQ_PRICE_BY_TIER.get(tier, tier))
        return None

    def build_ai_memory_snapshot(self, *, phase: str | None = None, ui_scale: float = 1.0) -> dict[str, Any]:
        """汇总实机视觉识别、跨回合棋盘/整备/装备缓存与影子大脑账本，供前端透视与画面 AR 叠层可视化。"""
        from env import GameCatalog, SHOP_SLOTS, STRAT_META

        brain = self._active_brain
        if brain is None and self._brains:
            brain = next(iter(self._brains.values()))
        catalog = brain.env.catalog if brain is not None else GameCatalog.load(self.data_dir)
        locked_fields = (
            (set(getattr(brain, "_override_locked_fields", ()) or ()) if brain is not None else set())
            | set(self._override_locked_fields)
        )
        pending_ovr = (
            self._pending_brain_override
            if (brain is None and isinstance(self._pending_brain_override, dict))
            else {}
        )

        map_id = self.match_map_id or (brain.env.map_data.map_id if brain is not None else catalog.map_ids[0])
        if "map_id" in locked_fields and brain is not None:
            map_id = str(brain.env.map_data.map_id)
        map_data = catalog.maps.get(map_id) or (brain.env.map_data if brain is not None else catalog.maps[catalog.map_ids[0]])

        st = self._last_live_state
        w = int(getattr(st, "width", 1280) or 1280)
        h = int(getattr(st, "height", 720) or 720)
        shop_exp = bool(getattr(st, "shop_expanded", True)) if st is not None else True
        eff_theme = str(getattr(st, "theme", "terminal") or "terminal") if st is not None else "terminal"

        def _op_role(op_spec: Any) -> str:
            if op_spec is None:
                return ""
            if getattr(op_spec, "is_healer", False):
                return "奶"
            return "近" if getattr(op_spec, "is_melee", False) else "远"

        if "strategy_id" in locked_fields and brain is not None:
            strat_id = str(getattr(brain.env, "strategy_id", "") or "")
        else:
            strat_id = self.match_strategy_id or (str(getattr(brain.env, "strategy_id", "") or "") if brain is not None else "")
        strat_name = ACTIVE_STRATEGY_DISPLAY.get(strat_id) or (
            STRAT_META[strat_id][1] if strat_id in STRAT_META else strat_id
        )

        banned_core = sorted(brain._match_banned_core) if ("banned_core" in locked_fields and brain is not None) else sorted(self.match_banned_core)
        banned_add = sorted(brain._match_banned_add) if ("banned_add" in locked_fields and brain is not None) else sorted(self.match_banned_add)
        avoid_covs = sorted(brain.avoid_covenants) if brain is not None else sorted(self.avoid_covenants)
        eff_banned_core = sorted(brain.env.banned_core) if brain is not None else sorted(self.match_banned_core | self.avoid_covenants)

        match_layers: dict[str, int] = {}
        if "layers" in locked_fields:
            if brain is not None:
                match_layers = {k: int(v) for k, v in brain.env.layers.items() if int(v) > 0}
            else:
                match_layers = {str(k): int(v) for k, v in self.match_layers.items() if int(v) > 0}
        elif st is not None and getattr(st, "covenant_layers", None):
            match_layers = {str(k): int(v) for k, v in st.covenant_layers.items() if int(v) > 0}
        elif self.match_layers:
            match_layers = {str(k): int(v) for k, v in self.match_layers.items() if int(v) > 0}
        elif brain is not None:
            match_layers = {k: int(v) for k, v in brain.env.layers.items() if int(v) > 0}

        # ── 7x4 战术棋盘格记忆 + AI 规划落位 ──
        planned_by_cell: dict[tuple[int, int], Any] = {}
        for pu in self._last_planned_units or ():
            planned_by_cell[(int(pu.col), int(pu.row))] = pu

        board_name_counts: dict[str, int] = {}
        for _nm in self.board_unit_records.values():
            if _nm:
                board_name_counts[str(_nm)] = board_name_counts.get(str(_nm), 0) + 1

        board_cells: list[dict[str, Any]] = []
        for row in range(4):
            for col in range(7):
                tile = map_data.tiles.get((col, row))
                if tile is None:
                    terrain_kind = "obstacle"
                    deployable = False
                    special = ""
                    dist_blue = None
                else:
                    deployable = True
                    terrain_kind = "high" if tile.is_high else ("sealed" if tile.is_sealed_ground else "route")
                    special = str(tile.special_terrain or "")
                    dist_blue = round(float(tile.dist_to_blue), 1)
                live_unit = str(self.board_unit_records.get((col, row), "") or "")
                live_occ = bool(live_unit or ((col, row) in self.occupied_board_cells))
                live_spec = catalog.operators.get(live_unit) if live_unit else None
                meta = self.board_unit_meta.get((col, row), {})
                pu = planned_by_cell.get((col, row))
                pt = self.geo.board_cell_point(col, row, w, h, shop_expanded=shop_exp)
                cell_norm_rect = self.geo.board_cell_norm_rect(col, row, w, h, shop_expanded=shop_exp)
                if live_occ:
                    cell_elite = meta.get("elite")
                    cell_facing = str(meta.get("facing") or "")
                    cell_equips = list(meta.get("equips") or [])
                    has_authoritative_meta = (
                        bool(meta)
                        and ("equips" in meta)
                        and ((col, row) in self.board_unit_meta)
                    )
                    if (
                        not cell_equips
                        and not has_authoritative_meta
                        and str(meta.get("source") or "") != "override"
                        and live_unit
                        and board_name_counts.get(live_unit, 0) == 1
                    ):
                        cell_equips = list(self.unit_equipped_items.get(live_unit, []))[:2]
                    if "inspect_status" in meta:
                        cell_status = str(meta.get("inspect_status") or "none")
                        cell_uncertain = bool(meta.get("uncertain", False))
                        cell_conf = round(float(meta.get("confidence", 1.0 if live_unit else 0.0)), 4)
                    elif live_unit:
                        cell_status = "none"
                        cell_uncertain = False
                        cell_conf = 1.0
                    else:
                        cell_status = "uninspected"
                        cell_uncertain = True
                        cell_conf = 0.0
                    cell_source = str(meta.get("source") or ("record" if live_unit else "occupied"))
                else:
                    cell_elite = False
                    cell_facing = ""
                    cell_equips = []
                    cell_status = "none"
                    cell_uncertain = False
                    cell_conf = 0.0
                    cell_source = ""
                board_cells.append(
                    {
                        "col": col,
                        "row": row,
                        "deployable": deployable,
                        "terrain_kind": terrain_kind,
                        "special": special,
                        "dist_to_blue": dist_blue,
                        "live_occupied": live_occ,
                        "live_unit": live_unit,
                        "name": live_unit,
                        "elite": cell_elite,
                        "facing": cell_facing,
                        "equips": cell_equips,
                        "live_role": _op_role(live_spec),
                        "live_tier": int(live_spec.tier) if live_spec is not None else 0,
                        "planned_unit": str(pu.unit.name) if pu is not None else "",
                        "planned_facing": str(pu.facing) if pu is not None else "",
                        "planned_elite": bool(getattr(pu.unit, "elite", False)) if pu is not None else False,
                        "norm_x": round(pt.x / max(1, w), 4),
                        "norm_y": round(pt.y / max(1, h), 4),
                        "norm_rect": cell_norm_rect,
                        "confidence": cell_conf,
                        "uncertain": cell_uncertain,
                        "inspect_status": cell_status,
                        "source": cell_source,
                    }
                )

        # ── 商店 6 卡位 OCR 识别与影子同步态 ──
        uncertain_set = set(getattr(st, "uncertain_shop_slots", ()) or ()) if st is not None else set()
        ocr_cards = getattr(st, "shop_cards", {}) if st is not None else {}
        shop_visuals = getattr(st, "shop_slot_visuals", {}) if st is not None else {}
        env_shop = brain.env.shop if brain is not None else []
        shop_locked = "shop" in locked_fields
        pending_shop_map: dict[int, dict[str, Any]] = {}
        if shop_locked and brain is None and isinstance(pending_ovr.get("shop"), (list, tuple)):
            for p_entry in pending_ovr["shop"]:
                if isinstance(p_entry, dict) and p_entry.get("slot") is not None:
                    p_slot = self._safe_int_val(p_entry.get("slot"))
                    if p_slot is not None and 0 <= p_slot < SHOP_SLOTS:
                        pending_shop_map[p_slot] = p_entry
        shop_items: list[dict[str, Any]] = []
        for s in range(SHOP_SLOTS):
            rd = ocr_cards.get(s) if isinstance(ocr_cards, dict) else None
            vis_entry = shop_visuals.get(s) if isinstance(shop_visuals, dict) else None
            sc = env_shop[s] if s < len(env_shop) else None
            ocr_name = str(rd.name) if rd is not None and rd.name else (str(vis_entry.get("name") or "") if isinstance(vis_entry, dict) else "")
            ocr_kind = str(rd.kind) if rd is not None and rd.kind else (str(vis_entry.get("kind") or "") if isinstance(vis_entry, dict) else "")
            ocr_price = int(rd.price) if (rd is not None and rd.price is not None) else None
            synced_name = str(sc.name) if (sc is not None and not sc.bought and sc.name) else ""
            synced_kind = str(sc.kind) if (sc is not None and sc.kind) else ocr_kind
            synced_tier = int(sc.tier) if (sc is not None and not sc.bought and sc.name) else 0
            synced_price = int(sc.price) if (sc is not None and not sc.bought and sc.name) else None

            if shop_locked and sc is not None:
                bought_out = bool(sc.bought) or (not synced_name)
                name_out = "" if bought_out else synced_name
                kind_out = "" if bought_out else synced_kind
                cost_out = None if bought_out else synced_price
                ocr_name_out = name_out
                ocr_kind_out = kind_out
                ocr_price_out = cost_out
                uncertain_out = False
                conf_out = 1.0 if not bought_out else 0.0
                status_out = "confirmed" if not bought_out else "none"
            elif shop_locked and brain is None:
                pe = pending_shop_map.get(s)
                if pe is not None:
                    p_nm = str(pe.get("name") or "").strip()
                    bought_out = bool(pe.get("bought", False)) or (not p_nm)
                    name_out = "" if bought_out else p_nm
                    p_op = catalog.operators.get(name_out) if name_out else None
                    p_eq = catalog.equipments.get(name_out) if name_out else None
                    raw_kd = str(pe.get("kind") or "").strip().lower()
                    if bought_out:
                        kind_out = ""
                    elif raw_kd in ("operator", "equipment"):
                        kind_out = raw_kd
                    elif p_eq is not None and p_op is None:
                        kind_out = "equipment"
                    elif p_op is not None:
                        kind_out = "operator"
                    else:
                        kind_out = raw_kd or "operator"
                    p_cost = self._safe_int_val(pe.get("cost"))
                    if bought_out:
                        cost_out = None
                    elif p_cost is not None:
                        cost_out = p_cost
                    elif p_op is not None or p_eq is not None:
                        cost_out = self._default_shop_card_cost(p_op, p_eq, kind_out)
                    else:
                        cost_out = None
                    synced_name = name_out
                    synced_kind = kind_out
                    synced_price = cost_out
                    if kind_out == "equipment" and p_eq is not None:
                        synced_tier = int(p_eq.tier)
                    elif p_op is not None:
                        synced_tier = int(p_op.tier)
                    elif p_eq is not None:
                        synced_tier = int(p_eq.tier)
                    else:
                        synced_tier = 0
                    ocr_name_out = name_out
                    ocr_kind_out = kind_out
                    ocr_price_out = cost_out
                    uncertain_out = False
                    conf_out = 1.0 if not bought_out else 0.0
                    status_out = "confirmed" if not bought_out else "none"
                else:
                    bought_out = True
                    name_out = ""
                    kind_out = ""
                    cost_out = None
                    synced_name = ""
                    synced_kind = ""
                    synced_price = None
                    synced_tier = 0
                    ocr_name_out = ""
                    ocr_kind_out = ""
                    ocr_price_out = None
                    uncertain_out = False
                    conf_out = 0.0
                    status_out = "none"
            else:
                has_pure_visual = bool(
                    rd is None
                    and isinstance(vis_entry, dict)
                    and (vis_entry.get("uncertain") or vis_entry.get("inspect_status") in ("uninspected", "failed"))
                )
                if has_pure_visual:
                    bought_out = False
                elif sc is not None:
                    bought_out = bool(sc.bought)
                else:
                    bought_out = rd is None or bool(rd.bought)
                name_out = ocr_name or synced_name
                kind_out = ocr_kind or synced_kind
                cost_out = ocr_price if ocr_price is not None else synced_price
                ocr_name_out = ocr_name
                ocr_kind_out = ocr_kind
                ocr_price_out = ocr_price
                rd_uncertain = bool(getattr(rd, "uncertain", False)) if rd is not None else False
                vis_uncertain = bool(vis_entry.get("uncertain", False)) if isinstance(vis_entry, dict) else False
                uncertain_out = bool((s in uncertain_set) or rd_uncertain or vis_uncertain)
                if rd is not None:
                    conf_out = round(float(rd.confidence), 2)
                elif isinstance(vis_entry, dict) and vis_entry.get("confidence") is not None:
                    conf_out = round(float(vis_entry.get("confidence", 0.0)), 2)
                else:
                    conf_out = 0.0
                explicit_st = (
                    self._shop_inspect_status.get(s)
                    or (getattr(rd, "inspect_status", None) if rd is not None else None)
                    or (vis_entry.get("inspect_status") if isinstance(vis_entry, dict) else None)
                )
                if explicit_st in ("confirmed", "failed", "uninspected"):
                    status_out = str(explicit_st)
                    if status_out == "confirmed":
                        uncertain_out = False
                elif uncertain_out:
                    status_out = "uninspected"
                else:
                    status_out = "none"

            ref_name = name_out
            op_sp = sc.op_spec if (sc is not None and sc.op_spec is not None and sc.name == ref_name) else catalog.operators.get(ref_name)
            eq_sp = sc.eq_spec if (sc is not None and sc.eq_spec is not None and sc.name == ref_name) else catalog.equipments.get(ref_name)
            if synced_tier == 0:
                if op_sp is not None:
                    synced_tier = int(op_sp.tier)
                elif eq_sp is not None:
                    synced_tier = int(eq_sp.tier)
            covs = list(op_sp.core_covenants) if op_sp is not None else []
            avoid_set_eff = brain.avoid_covenants if brain is not None else self.avoid_covenants
            avoid_blk = bool(
                op_sp is not None
                and op_sp.core_covenants
                and all(c in avoid_set_eff for c in op_sp.core_covenants)
            )
            rect = self.geo.shop_card_rect(s, w, h, k=ui_scale, theme=eff_theme)
            norm_r = (
                list(getattr(rd, "norm_rect", None) or [])
                or (list(vis_entry.get("norm_rect") or []) if isinstance(vis_entry, dict) else [])
                or [
                    round(rect.x / max(1, w), 4),
                    round(rect.y / max(1, h), 4),
                    round(rect.w / max(1, w), 4),
                    round(rect.h / max(1, h), 4),
                ]
            )
            shop_items.append(
                {
                    "slot": s,
                    "ocr_name": ocr_name_out,
                    "ocr_kind": ocr_kind_out,
                    "ocr_price": ocr_price_out,
                    "name": name_out,
                    "kind": kind_out,
                    "cost": cost_out,
                    "confidence": conf_out,
                    "uncertain": uncertain_out,
                    "inspect_status": status_out,
                    "synced_name": synced_name,
                    "synced_kind": synced_kind,
                    "synced_tier": synced_tier,
                    "synced_price": synced_price,
                    "bought": bought_out,
                    "covenants": covs,
                    "avoid_blocked": avoid_blk,
                    "norm_rect": norm_r,
                }
            )

        # ── 第 4 行 5 格装备区视觉占用与详情查名缓存 ──
        equip_locked = "equip_bag" in locked_fields
        eq_occ_set = set(int(x) for x in self._last_detected_equip_occ)
        eq_read_map = {} if equip_locked else {int(r.slot): r for r in (self._last_equip_readings or [])}
        equip_items: list[dict[str, Any]] = []
        for eq_s in range(5):
            rd_eq = self._inspected_equip_cache.get(eq_s)
            eread = eq_read_map.get(eq_s)
            ep = self.geo.equip_slot_point(eq_s, w, h, shop_expanded=shop_exp)
            if equip_locked:
                eq_name = str(rd_eq.name or "") if rd_eq is not None else ""
                eq_kind = str(rd_eq.kind or "") if rd_eq is not None else ""
                eq_role = str(rd_eq.equip_role or "any") if rd_eq is not None else "any"
                eq_conf = round(float(rd_eq.confidence), 2) if rd_eq is not None else 0.0
                eq_norm_r = self.geo.equip_slot_norm_rect(eq_s, w, h, shop_expanded=shop_exp)
                occluded = False
                eq_occ = bool(rd_eq is not None and eq_name)
                vis_occ = eq_occ
                eq_status = "confirmed" if eq_occ else "none"
                eq_uncertain = False
            else:
                vis_occ = eq_s in eq_occ_set
                occluded = bool(eread.occluded) if eread is not None else False
                eq_name = str(rd_eq.name or "") if rd_eq is not None else (str(eread.name or "") if eread is not None else "")
                eq_kind = str(rd_eq.kind or "") if rd_eq is not None else (str(eread.kind or "") if (eread is not None and eq_name) else "")
                eq_role = str(rd_eq.equip_role or "any") if rd_eq is not None else (str(eread.equip_role or "any") if eread is not None else "any")
                eq_conf = (
                    round(float(rd_eq.confidence), 2)
                    if rd_eq is not None
                    else (round(float(eread.confidence), 2) if eread is not None else 0.0)
                )
                same_eq_cam = (
                    self._last_equip_readings_expanded is None
                    or bool(self._last_equip_readings_expanded) == bool(shop_exp)
                )
                eq_norm_r = (
                    list(eread.norm_rect)
                    if (same_eq_cam and eread is not None and eread.norm_rect)
                    else self.geo.equip_slot_norm_rect(eq_s, w, h, shop_expanded=shop_exp)
                )
                eq_occ = bool(vis_occ or eq_name)
                explicit_eq_st = self._equip_inspect_status.get(eq_s)
                if explicit_eq_st in ("confirmed", "failed", "uninspected"):
                    eq_status = explicit_eq_st
                elif rd_eq is not None:
                    eq_status = "confirmed" if rd_eq.name else "failed"
                elif occluded or vis_occ:
                    eq_status = "uninspected"
                else:
                    eq_status = "none"
                eq_uncertain = bool(eq_status in ("uninspected", "failed") or (vis_occ and not eq_name) or occluded)
            equip_items.append(
                {
                    "slot": eq_s,
                    "visual_occupied": vis_occ,
                    "occupied": eq_occ,
                    "occluded": occluded,
                    "inspected_name": eq_name,
                    "name": eq_name,
                    "inspected_kind": eq_kind,
                    "equip_role": eq_role,
                    "role": eq_role,
                    "confidence": eq_conf,
                    "uncertain": eq_uncertain,
                    "inspect_status": eq_status,
                    "norm_x": round(ep.x / max(1, w), 4),
                    "norm_y": round(ep.y / max(1, h), 4),
                    "norm_rect": eq_norm_r,
                }
            )

        # ── 整备区 10 格视觉现扫与槽位跟踪记忆 ──
        bench_locked = "bench" in locked_fields
        bench_occ_set = set(int(x) for x in self._last_detected_bench_occ)
        bench_read_map = {} if bench_locked else {int(r.slot): r for r in (self._last_bench_readings or [])}
        tracked_bench: dict[int, str] = {}
        for bs, bn in self.live_bench_slots:
            if bn:
                tracked_bench[int(bs)] = str(bn)
        bench_items: list[dict[str, Any]] = []
        for bs in range(10):
            bname = tracked_bench.get(bs, "")
            bmeta = self.live_bench_meta.get(bs, {})
            bread = bench_read_map.get(bs)
            bsp = catalog.operators.get(bname) if bname else None
            bp = self.geo.bench_slot_point(bs, w, h, shop_expanded=shop_exp, k=ui_scale)
            vis_occ = bool(bname) if bench_locked else (bs in bench_occ_set)
            occ = bool(bname or vis_occ)
            if bmeta.get("elite") is not None:
                b_elite: Any = bool(bmeta["elite"])
            elif bread is not None and bread.elite is not None:
                b_elite = bool(bread.elite == 1)
            else:
                b_elite = False
            b_norm_r = (
                list(bread.norm_rect)
                if (bread is not None and bread.norm_rect)
                else self.geo.bench_slot_norm_rect(bs, w, h, shop_expanded=shop_exp, k=ui_scale)
            )
            if bench_locked and not bname:
                b_status = "none"
                b_uncertain = False
                b_conf = 0.0
            elif "inspect_status" in bmeta:
                b_status = str(bmeta.get("inspect_status") or "none")
                b_uncertain = bool(bmeta.get("uncertain", False))
                b_conf = round(float(bmeta.get("confidence", 1.0 if bname else 0.0)), 2)
            elif bname:
                b_status = "none"
                b_uncertain = False
                b_conf = 1.0
            elif vis_occ:
                b_status = "uninspected"
                b_uncertain = True
                b_conf = round(float(bread.confidence), 2) if bread is not None else 0.0
            else:
                b_status = "none"
                b_uncertain = False
                b_conf = 0.0
            bench_items.append(
                {
                    "slot": bs,
                    "visual_occupied": vis_occ,
                    "occupied": occ,
                    "tracked_name": bname,
                    "name": bname,
                    "elite": b_elite,
                    "role": _op_role(bsp),
                    "tier": int(bsp.tier) if bsp is not None else 0,
                    "confidence": b_conf,
                    "uncertain": b_uncertain,
                    "inspect_status": b_status,
                    "norm_x": round(bp.x / max(1, w), 4),
                    "norm_y": round(bp.y / max(1, h), 4),
                    "norm_rect": b_norm_r,
                }
            )

        # ── 影子大脑内部账本（StrongholdRLEnv） ──
        if brain is not None:
            counts = brain.env._covenant_counts()
            active_map = dict(brain.env._active_covenants(counts))
            cov_names = set(counts.keys()) | {k for k, v in brain.env.layers.items() if int(v) > 0}
            core_set = set(catalog.core_covenants)
            cov_items = []
            for cov in cov_names:
                cnt = int(counts.get(cov, 0))
                lay = int(brain.env.layers.get(cov, 0))
                stg = int(active_map.get(cov, 0))
                if cnt <= 0 and lay <= 0:
                    continue
                cov_items.append(
                    {
                        "name": cov,
                        "count": cnt,
                        "threshold": int(catalog.cov_threshold.get(cov, 3)),
                        "stage": stg,
                        "layers": lay,
                        "is_core": cov in core_set,
                    }
                )
            cov_items.sort(key=lambda x: (-x["stage"], -x["count"], -x["layers"], 0 if x["is_core"] else 1, x["name"]))
            shadow_layers = {k: int(v) for k, v in brain.env.layers.items() if int(v) > 0}
            shadow_data = {
                "covenants": cov_items,
                "board": [
                    {
                        "name": u.spec.name,
                        "tier": int(u.spec.tier),
                        "elite": bool(u.elite),
                        "role": _op_role(u.spec),
                        "equips": [e.spec.name for e in u.equips],
                    }
                    for u in brain.env.board
                ],
                "bench": [
                    {
                        "name": u.spec.name,
                        "tier": int(u.spec.tier),
                        "elite": bool(u.elite),
                        "role": _op_role(u.spec),
                        "equips": [e.spec.name for e in u.equips],
                    }
                    for u in brain.env.bench
                ],
                "equip_bag": [
                    {
                        "name": e.spec.name,
                        "tier": int(e.spec.tier),
                        "elite": bool(e.elite),
                    }
                    for e in brain.env.equip_bag
                ],
                "deploy_cap": int(brain.env.deploy_cap),
                "in_promo_shop": bool(brain.env.in_promo_shop),
                "round": int(brain.env.round_num),
                "money": int(brain.env.money),
                "level": int(brain.env.level),
                "hp": int(brain.env.hp),
                "strategy_id": str(brain.env.strategy_id or ""),
                "layers": shadow_layers,
                "board_count": len(brain.env.board),
                "bench_count": len(brain.env.bench),
                "equip_count": len(brain.env.equip_bag),
                "override_active": bool(locked_fields),
            }
        else:
            def _pending_int(field: str, default: int) -> int:
                if field in locked_fields and pending_ovr.get(field) is not None:
                    iv = self._safe_int_val(pending_ovr.get(field))
                    if iv is not None:
                        return self._clamp_override_scalar(field, iv)
                return self._clamp_override_scalar(field, default)

            shadow_data = {
                "covenants": [],
                "board": [],
                "bench": [],
                "equip_bag": [],
                "deploy_cap": _pending_int("deploy_cap", 8),
                "in_promo_shop": False,
                "round": _pending_int("round", int(self._override_round or self._last_turn_round or 1)),
                "money": _pending_int("money", 0),
                "level": _pending_int("level", 1),
                "hp": _pending_int("hp", 0),
                "strategy_id": strat_id,
                "layers": dict(match_layers),
                "board_count": len(self.board_unit_records),
                "bench_count": len(self.live_bench_slots),
                "equip_count": len(self._inspected_equip_cache),
                "override_active": bool(locked_fields),
            }

        def _locked_pending_int(field: str) -> int | None:
            if field in locked_fields and pending_ovr.get(field) is not None:
                iv = self._safe_int_val(pending_ovr.get(field))
                if iv is not None:
                    return self._clamp_override_scalar(field, iv)
            return None

        raw_rem = getattr(st, "remaining_deploy", None) if st is not None else None
        if "deploy_cap" in locked_fields and (brain is not None or pending_ovr.get("deploy_cap") is not None):
            if self._last_rem_deploy_corrected is not None:
                eff_rem: int | None = int(self._last_rem_deploy_corrected)
            elif brain is not None:
                eff_rem = max(0, int(brain.env.deploy_cap) - len(self.occupied_board_cells | set(self.board_unit_records.keys())))
            else:
                eff_rem = max(
                    0,
                    int(_locked_pending_int("deploy_cap") or 8)
                    - len(self.occupied_board_cells | set(self.board_unit_records.keys())),
                )
        else:
            eff_rem = self._last_rem_deploy_corrected if self._last_rem_deploy_corrected is not None else raw_rem
        raw_upg = getattr(st, "upgrade_cost", None) if st is not None else None
        sync_upg = (
            int(brain.env.upgrade_cost)
            if brain is not None
            else (_locked_pending_int("upgrade_cost") if "upgrade_cost" in locked_fields else raw_upg)
        )

        ocr_round = (
            int(brain.env.round_num)
            if ("round" in locked_fields and brain is not None)
            else (
                _locked_pending_int("round")
                if ("round" in locked_fields and _locked_pending_int("round") is not None)
                else (
                    int(self._override_round)
                    if ("round" in locked_fields and self._override_round is not None)
                    else (
                        int(st.round_num)
                        if (st is not None and st.round_num is not None)
                        else (int(brain.env.round_num) if brain is not None else None)
                    )
                )
            )
        )
        ocr_money = (
            int(brain.env.money)
            if ("money" in locked_fields and brain is not None)
            else (
                _locked_pending_int("money")
                if ("money" in locked_fields and _locked_pending_int("money") is not None)
                else (
                    int(st.money)
                    if (st is not None and st.money is not None)
                    else (int(brain.env.money) if brain is not None else None)
                )
            )
        )
        ocr_level = (
            int(brain.env.level)
            if ("level" in locked_fields and brain is not None)
            else (
                _locked_pending_int("level")
                if ("level" in locked_fields and _locked_pending_int("level") is not None)
                else (
                    int(st.level)
                    if (st is not None and st.level is not None)
                    else (int(brain.env.level) if brain is not None else None)
                )
            )
        )
        ocr_hp = (
            int(brain.env.hp)
            if ("hp" in locked_fields and brain is not None)
            else (
                _locked_pending_int("hp")
                if ("hp" in locked_fields and _locked_pending_int("hp") is not None)
                else (
                    int(st.hp)
                    if (st is not None and getattr(st, "hp", None) is not None)
                    else (int(brain.env.hp) if brain is not None else None)
                )
            )
        )
        ocr_upg = (
            int(brain.env.upgrade_cost)
            if ("upgrade_cost" in locked_fields and brain is not None)
            else (
                _locked_pending_int("upgrade_cost")
                if ("upgrade_cost" in locked_fields and _locked_pending_int("upgrade_cost") is not None)
                else (int(sync_upg) if sync_upg is not None else (int(raw_upg) if raw_upg is not None else None))
            )
        )
        ocr_refresh = (
            int(brain.env.refresh_cost)
            if ("refresh_cost" in locked_fields and brain is not None)
            else (
                _locked_pending_int("refresh_cost")
                if ("refresh_cost" in locked_fields and _locked_pending_int("refresh_cost") is not None)
                else (
                    int(st.refresh_cost)
                    if (st is not None and getattr(st, "refresh_cost", None) is not None)
                    else (int(brain.env.refresh_cost) if brain is not None else None)
                )
            )
        )
        ocr_free_ref = (
            int(brain.env.free_refreshes)
            if ("free_refreshes" in locked_fields and brain is not None)
            else (
                _locked_pending_int("free_refreshes")
                if ("free_refreshes" in locked_fields and _locked_pending_int("free_refreshes") is not None)
                else int(getattr(st, "free_refreshes", 0) or (brain.env.free_refreshes if brain is not None else 0))
            )
        )
        ocr_frozen = (
            bool(brain.env.frozen)
            if ("frozen" in locked_fields and brain is not None)
            else (
                bool(pending_ovr["frozen"])
                if ("frozen" in locked_fields and pending_ovr.get("frozen") is not None)
                else (getattr(st, "frozen", None) if st is not None else (bool(brain.env.frozen) if brain is not None else None))
            )
        )
        phase_str = str(phase or self._last_phase_tag)
        is_ready_val = bool(getattr(st, "is_ready", False))
        uncertain_shop_list = (
            []
            if shop_locked
            else sorted(
                int(item["slot"])
                for item in shop_items
                if item.get("uncertain") and not item.get("bought")
            )
        )

        return {
            "ts": round(time.time(), 3),
            "updated_at": time.strftime("%H:%M:%S"),
            "phase": phase_str,
            "patch_version": "2.8.01",
            "is_v7": bool(brain.is_v7_tile_model) if brain is not None else False,
            "match": {
                "engine": brain.active_engine_name if brain is not None else "未初始化大脑",
                "is_v7": bool(brain.is_v7_tile_model) if brain is not None else False,
                "strategy_id": strat_id,
                "strategy_name": strat_name,
                "closeout_cost": int(self._closeout_cost) if strat_id == "band_closeout" else None,
                "closeout_used_round": int(self._closeout_used_round) if strat_id == "band_closeout" else 0,
                "strategy_candidates": list(self._last_strategy_cands),
                "map_id": map_data.map_id,
                "map_name": map_data.name,
                "map_locked": bool(self.match_map_id),
                "posture": self._last_posture,
                "banned_core": banned_core,
                "banned_add": banned_add,
                "avoid_covenants": avoid_covs,
                "effective_banned_core": eff_banned_core,
                "layers": match_layers,
                "matches_finished": int(self._matches_finished),
                "match_results": list(self._match_results[-10:]),
                "last_reward": self._last_reward_info,
            },
            "ocr": {
                "has_frame": st is not None,
                "resolution": f"{w}x{h}" if st is not None else "-",
                "width": w,
                "height": h,
                "is_rest_phase": bool(getattr(st, "is_rest_phase", False)),
                "is_ready": is_ready_val,
                "ready": is_ready_val,
                "phase": phase_str,
                "is_question_round": bool(getattr(st, "is_question_round", False)),
                "shop_expanded": shop_exp,
                "in_promo_pick": bool(getattr(st, "in_promo_pick", False)),
                "round": ocr_round,
                "money": ocr_money,
                "level": ocr_level,
                "hp": ocr_hp,
                "covenant_layers": dict(match_layers),
                "upgrade_cost": ocr_upg,
                "upgrade_cost_raw": (
                    int(ocr_upg)
                    if ("upgrade_cost" in locked_fields and ocr_upg is not None)
                    else (int(raw_upg) if raw_upg is not None else None)
                ),
                "upgrade_cost_synced": int(sync_upg) if sync_upg is not None else None,
                "upgrade_blocked": bool(brain is not None and brain.upgrade_blocked_round == brain.env.round_num),
                "upgrade_pending": bool(getattr(st, "upgrade_pending", False)),
                "refresh_cost": ocr_refresh,
                "frozen": ocr_frozen,
                "free_refreshes": ocr_free_ref,
                "hand_full": bool(getattr(st, "hand_full", False)),
                "remaining_deploy": int(eff_rem) if eff_rem is not None else None,
                "remaining_deploy_raw": int(raw_rem) if raw_rem is not None else None,
                "remaining_deploy_eff": int(eff_rem) if eff_rem is not None else None,
                "raw_banner": str(getattr(st, "raw_banner", "") or ""),
                "raw_ready": str(getattr(st, "raw_ready", "") or ""),
                "uncertain_shop_slots": uncertain_shop_list,
            },
            "board": {
                "live_count": len(self.occupied_board_cells | set(self.board_unit_records.keys())),
                "named_count": len(self.board_unit_records),
                "cells": board_cells,
            },
            "shop": shop_items,
            "equip_slots": equip_items,
            "bench_slots": bench_items,
            "shadow": shadow_data,
        }

    @staticmethod
    def _clamp_override_scalar(field: str, val: int) -> int:
        if field == "round":
            return max(1, min(15, int(val)))
        if field == "level":
            return max(1, min(6, int(val)))
        if field == "deploy_cap":
            return max(1, min(12, int(val)))
        if field in ("money", "hp", "upgrade_cost", "refresh_cost", "free_refreshes"):
            return max(0, int(val))
        return int(val)

    @staticmethod
    def _safe_int_val(val: Any) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, int):
            return int(val)
        if isinstance(val, float):
            if not math.isfinite(val):
                return None
            try:
                return int(val)
            except (ValueError, OverflowError):
                return None
        if isinstance(val, str):
            txt = val.strip()
            if not txt:
                return None
            try:
                fv = float(txt)
            except (ValueError, OverflowError):
                return None
            if not math.isfinite(fv):
                return None
            try:
                return int(fv)
            except (ValueError, OverflowError):
                return None
        return None

    @staticmethod
    def _parse_covenant_container(raw_val: Any) -> set[str]:
        if raw_val is None:
            return set()
        if isinstance(raw_val, str):
            return {x.strip() for x in raw_val.replace("，", ",").split(",") if x.strip()}
        if isinstance(raw_val, (list, tuple, set, frozenset)):
            return {str(x).strip() for x in raw_val if str(x).strip()}
        return set()

    _OVERRIDE_UNLOCK_ALIASES: dict[str, str] = {
        "round_num": "round",
        "bench_slots": "bench",
        "equip_slots": "equip_bag",
        "covenant_layers": "layers",
        "upgrade_cost_synced": "upgrade_cost",
        "upgrade_cost_raw": "upgrade_cost",
        "remaining_deploy_eff": "remaining_deploy",
        "remaining_deploy_raw": "remaining_deploy",
    }

    @classmethod
    def _canonicalize_override_unlock(cls, raw_val: Any) -> Any:
        if isinstance(raw_val, bool) or raw_val is None:
            return raw_val
        if isinstance(raw_val, str):
            su = raw_val.strip()
            return cls._OVERRIDE_UNLOCK_ALIASES.get(su, su)
        if isinstance(raw_val, (list, tuple, set, frozenset)):
            out: list[str] = []
            seen: set[str] = set()
            for item_u in raw_val:
                su = str(item_u).strip()
                if not su:
                    continue
                canon_u = cls._OVERRIDE_UNLOCK_ALIASES.get(su, su)
                if canon_u not in seen:
                    seen.add(canon_u)
                    out.append(canon_u)
            return out
        return raw_val

    @classmethod
    def _normalize_override_payload(
        cls,
        override: dict[str, Any],
        *,
        valid_operators: Any = None,
        valid_equipments: Any = None,
    ) -> dict[str, Any]:
        """将扁平或 POST /api/ai-memory 嵌套格式的覆盖请求规范化为统一结构。"""
        if not isinstance(override, dict):
            raise TypeError("override must be a dict")

        payload: dict[str, Any] = dict(override)
        if "patch" in override and override["patch"] is not None:
            patch_obj = override["patch"]
            if not isinstance(patch_obj, dict):
                raise TypeError("override['patch'] must be a dict")
            merged = {k: v for k, v in override.items() if k != "patch"}
            merged.update(patch_obj)
            payload = merged

        brain_ovr: dict[str, Any] = {}
        for passthrough in ("clear_override", "unlock", "layers_replace", "shop_replace"):
            if passthrough in payload:
                val = payload[passthrough]
                if passthrough in ("clear_override", "unlock"):
                    val = cls._canonicalize_override_unlock(val)
                brain_ovr[passthrough] = val

        ocr_sec = payload.get("ocr") if isinstance(payload.get("ocr"), dict) else {}
        match_sec = payload.get("match") if isinstance(payload.get("match"), dict) else {}
        shadow_sec = payload.get("shadow") if isinstance(payload.get("shadow"), dict) else {}

        # 1. map_id & strategy_id & bans & layers
        map_val = payload.get("map_id") if "map_id" in payload else match_sec.get("map_id")
        if map_val is not None:
            brain_ovr["map_id"] = str(map_val).strip()

        strat_val = (
            payload.get("strategy_id")
            if "strategy_id" in payload
            else (match_sec.get("strategy_id") if "strategy_id" in match_sec else shadow_sec.get("strategy_id"))
        )
        if strat_val is not None:
            brain_ovr["strategy_id"] = str(strat_val).strip()

        if "avoid_covenants" in payload or "avoid_covenants" in match_sec:
            raw_av = payload.get("avoid_covenants") if "avoid_covenants" in payload else match_sec.get("avoid_covenants")
            if raw_av is None:
                brain_ovr["avoid_covenants"] = []
            else:
                brain_ovr["avoid_covenants"] = raw_av

        if "banned_core" in payload or "banned_core" in match_sec:
            raw_bc = payload.get("banned_core") if "banned_core" in payload else match_sec.get("banned_core")
            if raw_bc is not None:
                brain_ovr["banned_core"] = raw_bc

        if "banned_add" in payload or "banned_add" in match_sec:
            raw_ba = payload.get("banned_add") if "banned_add" in payload else match_sec.get("banned_add")
            if raw_ba is not None:
                brain_ovr["banned_add"] = raw_ba

        layers_val: Any = None
        layers_from_top_or_match = False
        for src_map, allow_replace in (
            (payload, True),
            (match_sec, True),
            (ocr_sec, False),
            (shadow_sec, False),
        ):
            for lk in ("layers", "covenant_layers"):
                cand = src_map.get(lk)
                if isinstance(cand, dict):
                    layers_val = cand
                    layers_from_top_or_match = allow_replace
                    break
            if isinstance(layers_val, dict):
                break
        if isinstance(layers_val, dict):
            brain_ovr["layers"] = dict(layers_val)
            if "layers_replace" not in brain_ovr and layers_from_top_or_match:
                if "layers_replace" in payload and payload["layers_replace"] is not None:
                    brain_ovr["layers_replace"] = bool(payload["layers_replace"])
                elif "layers_replace" in match_sec and match_sec["layers_replace"] is not None:
                    brain_ovr["layers_replace"] = bool(match_sec["layers_replace"])
                else:
                    brain_ovr["layers_replace"] = False

        # 2. round & scalars
        round_raw = None
        for r_src in (payload, ocr_sec, shadow_sec):
            if "round" in r_src and r_src["round"] is not None:
                round_raw = r_src["round"]
                break
            if "round_num" in r_src and r_src["round_num"] is not None:
                round_raw = r_src["round_num"]
                break
        if round_raw is not None:
            r_int = cls._safe_int_val(round_raw)
            if r_int is not None:
                brain_ovr["round"] = cls._clamp_override_scalar("round", r_int)

        scalar_aliases: dict[str, tuple[str, ...]] = {
            "money": ("money",),
            "level": ("level",),
            "hp": ("hp",),
            "upgrade_cost": ("upgrade_cost", "upgrade_cost_synced", "upgrade_cost_raw"),
            "refresh_cost": ("refresh_cost",),
            "free_refreshes": ("free_refreshes",),
            "frozen": ("frozen",),
            "deploy_cap": ("deploy_cap",),
        }
        for dst_k, src_keys in scalar_aliases.items():
            for src_map in (payload, ocr_sec, shadow_sec):
                found = False
                for sk in src_keys:
                    if sk in src_map and src_map[sk] is not None:
                        if dst_k == "frozen":
                            brain_ovr[dst_k] = bool(src_map[sk])
                        else:
                            iv = cls._safe_int_val(src_map[sk])
                            if iv is not None:
                                brain_ovr[dst_k] = cls._clamp_override_scalar(dst_k, iv)
                        found = True
                        break
                if found:
                    break

        rem_deploy_ovr: int | None = None
        for src_map in (payload, ocr_sec):
            for rk in ("remaining_deploy", "remaining_deploy_eff", "remaining_deploy_raw"):
                if rk in src_map and src_map[rk] is not None:
                    rem_deploy_ovr = cls._safe_int_val(src_map[rk])
                    if rem_deploy_ovr is not None:
                        break
            if rem_deploy_ovr is not None:
                break

        # 3. board（支持 list 或 {"cells": [...]}）
        facing_alias = {
            "right": "right",
            "r": "right",
            "右": "right",
            "left": "left",
            "l": "left",
            "左": "left",
            "down": "down",
            "d": "down",
            "下": "down",
            "up": "up",
            "u": "up",
            "上": "up",
        }
        raw_board = payload.get("board")
        board_items_raw: list[Any] | None = None
        if isinstance(raw_board, dict) and isinstance(raw_board.get("cells"), (list, tuple)):
            board_items_raw = list(raw_board["cells"])
        elif isinstance(raw_board, (list, tuple)):
            board_items_raw = list(raw_board)

        def _clean_unit_equips(raw_eqs: Any) -> tuple[list[Any], list[str], list[dict[str, Any]]]:
            if not isinstance(raw_eqs, (list, tuple)):
                return [], [], []
            norm_items: list[Any] = []
            norm_names: list[str] = []
            norm_meta_items: list[dict[str, Any]] = []
            for eq_it in raw_eqs:
                eq_elite = False
                if isinstance(eq_it, str):
                    eq_nm = eq_it.strip()
                elif isinstance(eq_it, dict):
                    eq_nm = str(eq_it.get("name") or "").strip()
                    eq_elite = bool(eq_it.get("elite", False))
                else:
                    continue
                if eq_nm.endswith("★"):
                    eq_nm = eq_nm[:-1].strip()
                    eq_elite = True
                if not eq_nm:
                    continue
                if valid_equipments is not None and eq_nm not in valid_equipments:
                    continue
                norm_names.append(eq_nm)
                norm_items.append({"name": eq_nm, "elite": eq_elite} if eq_elite else eq_nm)
                norm_meta_items.append({"name": eq_nm, "elite": eq_elite})
                if len(norm_names) >= 2:
                    break
            return norm_items, norm_names, norm_meta_items

        board_meta_entries: list[dict[str, Any]] = []
        if board_items_raw is not None:
            dedup_brain_board: dict[tuple[int, int], dict[str, Any]] = {}
            dedup_meta_board: dict[tuple[int, int], dict[str, Any]] = {}
            for entry in board_items_raw:
                if not isinstance(entry, dict):
                    continue
                if "occupied" in entry and not entry.get("occupied"):
                    continue
                nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("live_unit") or "")).strip()
                if "live_occupied" in entry and not entry.get("live_occupied") and not nm:
                    continue
                if not nm:
                    continue
                if valid_operators is not None and nm not in valid_operators:
                    continue
                col_i = cls._safe_int_val(entry.get("col"))
                row_i = cls._safe_int_val(entry.get("row"))
                if col_i is None or row_i is None or not (0 <= col_i < 7 and 0 <= row_i < 4):
                    continue
                elite_val = entry.get("elite")
                if elite_val is None:
                    elite_val = entry.get("live_elite")
                elite_b = bool(elite_val) if elite_val is not None else False
                f_raw = str(entry.get("facing") or entry.get("live_facing") or "right").strip().lower()
                facing_s = facing_alias.get(f_raw, "right")
                eq_items, eq_names, eq_meta_items = _clean_unit_equips(entry.get("equips"))
                cell_k = (col_i, row_i)
                item_norm = {
                    "col": col_i,
                    "row": row_i,
                    "name": nm,
                    "elite": elite_b,
                    "facing": facing_s,
                    "equips": eq_items,
                    "occupied": True,
                }
                dedup_brain_board.pop(cell_k, None)
                dedup_brain_board[cell_k] = item_norm
                dedup_meta_board.pop(cell_k, None)
                dedup_meta_board[cell_k] = {
                    "col": col_i,
                    "row": row_i,
                    "name": nm,
                    "elite": elite_b,
                    "facing": facing_s,
                    "equips": eq_names[:2],
                    "equip_items": eq_meta_items[:2],
                }
            brain_ovr["board"] = list(dedup_brain_board.values())
            board_meta_entries = list(dedup_meta_board.values())

        # 4. bench / bench_slots
        raw_bench = payload.get("bench") if "bench" in payload else payload.get("bench_slots")
        bench_entries: list[dict[str, Any]] = []
        if isinstance(raw_bench, (list, tuple)):
            dedup_brain_bench: dict[int, dict[str, Any]] = {}
            dedup_meta_bench: dict[int, dict[str, Any]] = {}
            for idx_b, entry in enumerate(raw_bench):
                if not isinstance(entry, dict):
                    continue
                occ_flag = entry.get("occupied")
                if occ_flag is None and "visual_occupied" in entry:
                    occ_flag = entry.get("visual_occupied")
                nm = str(
                    entry.get("name")
                    if entry.get("name") is not None
                    else (entry.get("tracked_name") or "")
                ).strip()
                if occ_flag is False or not nm:
                    continue
                if valid_operators is not None and nm not in valid_operators:
                    continue
                slot_i = cls._safe_int_val(entry.get("slot"))
                if slot_i is None:
                    slot_i = idx_b
                slot_i = max(0, min(9, slot_i))
                elite_b = bool(entry.get("elite", False))
                eq_items, eq_names, eq_meta_items = _clean_unit_equips(entry.get("equips"))
                dedup_brain_bench.pop(slot_i, None)
                dedup_brain_bench[slot_i] = {
                    "slot": slot_i,
                    "name": nm,
                    "elite": elite_b,
                    "equips": eq_items,
                    "occupied": True,
                }
                dedup_meta_bench.pop(slot_i, None)
                dedup_meta_bench[slot_i] = {
                    "slot": slot_i,
                    "name": nm,
                    "elite": elite_b,
                    "equips": eq_names[:2],
                    "equip_items": eq_meta_items[:2],
                    "occupied": True,
                }
            brain_ovr["bench"] = [dedup_brain_bench[s_k] for s_k in sorted(dedup_brain_bench.keys())]
            bench_entries = [dedup_meta_bench[s_k] for s_k in sorted(dedup_meta_bench.keys())]

        # 5. equip_bag / equip_slots
        raw_eq = payload.get("equip_bag") if "equip_bag" in payload else payload.get("equip_slots")
        equip_entries: list[dict[str, Any]] = []
        if isinstance(raw_eq, (list, tuple)):
            dedup_bag: dict[int, dict[str, Any]] = {}
            for idx_e, entry in enumerate(raw_eq):
                if isinstance(entry, str):
                    nm = entry.strip()
                    if not nm:
                        continue
                    slot_i = max(0, min(4, idx_e))
                    elite_b = nm.endswith("★")
                    clean_nm = nm[:-1].strip() if elite_b else nm
                    if not clean_nm or (valid_equipments is not None and clean_nm not in valid_equipments):
                        continue
                    e_item = {"slot": slot_i, "name": clean_nm, "elite": elite_b, "role": "any", "occupied": True}
                    dedup_bag.pop(slot_i, None)
                    dedup_bag[slot_i] = e_item
                    continue
                if not isinstance(entry, dict):
                    continue
                occ_flag = entry.get("occupied")
                if occ_flag is None and "visual_occupied" in entry:
                    occ_flag = entry.get("visual_occupied")
                nm = str(
                    entry.get("name")
                    if entry.get("name") is not None
                    else (entry.get("inspected_name") or "")
                ).strip()
                if occ_flag is False or not nm:
                    continue
                elite_b = bool(entry.get("elite", False))
                if nm.endswith("★"):
                    nm = nm[:-1].strip()
                    elite_b = True
                if not nm or (valid_equipments is not None and nm not in valid_equipments):
                    continue
                slot_i = cls._safe_int_val(entry.get("slot"))
                if slot_i is None:
                    slot_i = idx_e
                slot_i = max(0, min(4, slot_i))
                role_s = str(entry.get("role") or entry.get("equip_role") or "any").strip() or "any"
                e_item = {"slot": slot_i, "name": nm, "elite": elite_b, "role": role_s, "occupied": True}
                dedup_bag.pop(slot_i, None)
                dedup_bag[slot_i] = e_item
            equip_entries = [dedup_bag[s_k] for s_k in sorted(dedup_bag.keys())]
            brain_ovr["equip_bag"] = list(equip_entries)

        # 6. shop
        raw_shop = payload.get("shop")
        shop_entries: list[dict[str, Any]] = []
        if isinstance(raw_shop, (list, tuple)):
            brain_shop: list[dict[str, Any]] = []
            for entry in raw_shop:
                if not isinstance(entry, dict) or entry.get("slot") is None:
                    continue
                slot_i = cls._safe_int_val(entry.get("slot"))
                if slot_i is None or not (0 <= slot_i < 6):
                    continue
                nm = str(entry.get("name") or entry.get("synced_name") or entry.get("ocr_name") or "").strip()
                kd = str(entry.get("kind") or entry.get("synced_kind") or entry.get("ocr_kind") or "auto").strip().lower()
                raw_c = (
                    entry.get("cost")
                    if entry.get("cost") is not None
                    else (
                        entry.get("price")
                        if entry.get("price") is not None
                        else (entry.get("synced_price") if entry.get("synced_price") is not None else entry.get("ocr_price"))
                    )
                )
                c_int = cls._safe_int_val(raw_c)
                bought_b = bool(entry.get("bought", False)) or (not nm)
                s_item: dict[str, Any] = {
                    "slot": slot_i,
                    "name": "" if bought_b else nm,
                    "kind": kd or "auto",
                    "bought": bought_b,
                }
                if c_int is not None:
                    s_item["cost"] = c_int
                brain_shop.append(s_item)
                shop_entries.append(s_item)
            brain_ovr["shop"] = brain_shop
            if brain_ovr.get("shop_replace") is None and (len(raw_shop) >= 6 or len(raw_shop) == 0):
                brain_ovr["shop_replace"] = True

        return {
            "brain_ovr": brain_ovr,
            "board_meta_entries": board_meta_entries,
            "bench_entries": bench_entries,
            "equip_entries": equip_entries,
            "shop_entries": shop_entries,
            "remaining_deploy_override": rem_deploy_ovr,
            "has_board": board_items_raw is not None,
            "has_bench": isinstance(raw_bench, (list, tuple)),
            "has_equip": isinstance(raw_eq, (list, tuple)),
            "has_shop": isinstance(raw_shop, (list, tuple)),
        }

    def _clear_controller_override_locks(self, fields: Any = None) -> None:
        if fields is None:
            prev_ocr_rnd = max(
                int(self._override_ocr_round or 0),
                int(self._last_observed_ocr_round or 0),
            )
            had_round_lock = "round" in self._override_locked_fields
            self._override_locked_fields.clear()
            self._override_round = None
            self._override_ocr_round = None
            self._pending_brain_override = None
            self._last_rem_deploy_corrected = None
            if prev_ocr_rnd > 0 and (had_round_lock or self._last_turn_round > prev_ocr_rnd):
                r_restore = max(1, min(15, int(prev_ocr_rnd)))
                if self._last_turn_round > 0:
                    self._last_turn_round = r_restore
                    self._last_posture = self._posture_for_round(r_restore)
                if self._last_live_state is not None:
                    self._last_live_state.round_num = r_restore
                if self._last_observed_ocr_round > 0:
                    self._last_observed_ocr_round = max(self._last_observed_ocr_round, r_restore)
            return
        if isinstance(fields, str):
            items = [fields]
        elif isinstance(fields, (list, tuple, set, frozenset)):
            items = list(fields)
        else:
            return
        prev_ocr_rnd = max(
            int(self._override_ocr_round or 0),
            int(self._last_observed_ocr_round or 0),
        ) or None
        round_requested = False
        for f in items:
            raw_fk = str(f).strip()
            fk = self._OVERRIDE_UNLOCK_ALIASES.get(raw_fk, raw_fk)
            if fk == "round":
                round_requested = True
            self._override_locked_fields.discard(fk)
            if fk == "deploy_cap":
                self._last_rem_deploy_corrected = None
            if isinstance(self._pending_brain_override, dict):
                if fk == "round":
                    self._pending_brain_override.pop("round", None)
                    self._pending_brain_override.pop("round_num", None)
                elif fk == "bench":
                    self._pending_brain_override.pop("bench", None)
                    self._pending_brain_override.pop("bench_slots", None)
                elif fk == "equip_bag":
                    self._pending_brain_override.pop("equip_bag", None)
                    self._pending_brain_override.pop("equip_slots", None)
                elif fk == "shop":
                    self._pending_brain_override.pop("shop", None)
                    self._pending_brain_override.pop("shop_replace", None)
                elif fk == "layers":
                    self._pending_brain_override.pop("layers", None)
                    self._pending_brain_override.pop("covenant_layers", None)
                    self._pending_brain_override.pop("layers_replace", None)
                elif fk == "upgrade_cost":
                    self._pending_brain_override.pop("upgrade_cost", None)
                    self._pending_brain_override.pop("upgrade_cost_synced", None)
                    self._pending_brain_override.pop("upgrade_cost_raw", None)
                else:
                    self._pending_brain_override.pop(fk, None)
        if "round" not in self._override_locked_fields:
            if (
                round_requested
                and prev_ocr_rnd is not None
                and int(prev_ocr_rnd) > 0
            ):
                r_restore = max(1, min(15, int(prev_ocr_rnd)))
                if self._override_locked_fields:
                    self._override_round = r_restore
                if self._last_turn_round > 0:
                    self._last_turn_round = r_restore
                    self._last_posture = self._posture_for_round(r_restore)
                if self._last_live_state is not None:
                    self._last_live_state.round_num = r_restore
                if self._last_observed_ocr_round > 0:
                    self._last_observed_ocr_round = max(self._last_observed_ocr_round, r_restore)
            self._override_ocr_round = None
        if not self._override_locked_fields:
            self._override_round = None
            self._override_ocr_round = None
            self._pending_brain_override = None

    def _sync_override_locks_from_brain(self, brain: OnnxStrongholdBrain | None) -> None:
        if brain is None:
            return
        b_locks = set(getattr(brain, "_override_locked_fields", ()) or ())
        self._override_locked_fields = b_locks
        self._override_round = getattr(brain, "_override_round", None)
        self._override_ocr_round = getattr(brain, "_override_ocr_round", None)

    def _reconcile_live_state_with_locks(self, st: Any, brain: OnnxStrongholdBrain | None) -> None:
        """在 brain.sync_live_state 后同步锁生命周期，并将被锁定字段的最新影子值回填至 st，防止旧 OCR 回滚快照/后续动作。"""
        if brain is not None:
            self._sync_override_locks_from_brain(brain)
        if st is None:
            return
        locked = set(self._override_locked_fields)
        if not locked:
            return

        if brain is None:
            pending_ovr = self._pending_brain_override if isinstance(self._pending_brain_override, dict) else {}
            if "round" in locked:
                r_val = self._safe_int_val(pending_ovr.get("round"))
                if r_val is None:
                    r_val = self._override_round
                if r_val is not None:
                    r_clamped = max(1, min(15, int(r_val)))
                    st.round_num = r_clamped
                    self._last_turn_round = r_clamped
            if "money" in locked and pending_ovr.get("money") is not None:
                mv = self._safe_int_val(pending_ovr.get("money"))
                if mv is not None:
                    st.money = max(0, mv)
            if "level" in locked and pending_ovr.get("level") is not None:
                lv = self._safe_int_val(pending_ovr.get("level"))
                if lv is not None:
                    st.level = max(1, min(6, lv))
            if "hp" in locked and pending_ovr.get("hp") is not None:
                hv = self._safe_int_val(pending_ovr.get("hp"))
                if hv is not None:
                    st.hp = max(0, hv)
            if "upgrade_cost" in locked and pending_ovr.get("upgrade_cost") is not None:
                uv = self._safe_int_val(pending_ovr.get("upgrade_cost"))
                if uv is not None:
                    st.upgrade_cost = max(0, uv)
            if "refresh_cost" in locked and pending_ovr.get("refresh_cost") is not None:
                rv = self._safe_int_val(pending_ovr.get("refresh_cost"))
                if rv is not None:
                    st.refresh_cost = max(0, rv)
            if "free_refreshes" in locked and pending_ovr.get("free_refreshes") is not None:
                fv = self._safe_int_val(pending_ovr.get("free_refreshes"))
                if fv is not None:
                    st.free_refreshes = max(0, fv)
            if "frozen" in locked and pending_ovr.get("frozen") is not None:
                st.frozen = bool(pending_ovr.get("frozen"))
            if "deploy_cap" in locked and self._last_rem_deploy_corrected is not None:
                st.remaining_deploy = int(self._last_rem_deploy_corrected)
            if "layers" in locked:
                st.covenant_layers = {str(k): int(v) for k, v in self.match_layers.items() if int(v) > 0}
            if "shop" in locked:
                from env import GameCatalog

                catalog = GameCatalog.load(self.data_dir)
                w = int(getattr(st, "width", 1280) or 1280)
                h = int(getattr(st, "height", 720) or 720)
                eff_theme = str(getattr(st, "theme", "terminal") or "terminal")
                new_cards: dict[int, ShopSlotReading] = {}
                new_vis: dict[int, dict[str, Any]] = {}
                for entry in (pending_ovr.get("shop") or []):
                    if not isinstance(entry, dict) or entry.get("slot") is None:
                        continue
                    s = self._safe_int_val(entry.get("slot"))
                    if s is None or not (0 <= s < 6):
                        continue
                    nm = str(entry.get("name") or "").strip()
                    if bool(entry.get("bought", False)) or not nm:
                        continue
                    op_sp = catalog.operators.get(nm)
                    eq_sp = catalog.equipments.get(nm)
                    raw_kd = str(entry.get("kind") or "").strip().lower()
                    if raw_kd in ("operator", "equipment"):
                        kd = raw_kd
                    elif eq_sp is not None and op_sp is None:
                        kd = "equipment"
                    else:
                        kd = "operator"
                    c_int = self._safe_int_val(entry.get("cost"))
                    if c_int is None:
                        c_int = self._default_shop_card_cost(op_sp, eq_sp, kd)
                        if c_int is None:
                            c_int = 3
                    norm_r = self.geo.shop_card_norm_rect(s, w, h, theme=eff_theme)
                    old_c = st.shop_cards.get(s) if isinstance(getattr(st, "shop_cards", None), dict) else None
                    tap_p = old_c.tap_point if (old_c is not None and old_c.tap_point is not None) else None
                    if tap_p is None:
                        tp = self.geo.shop_card_tap(s, w, h, theme=eff_theme)
                        tap_p = (tp.x, tp.y)
                    new_cards[s] = ShopSlotReading(
                        slot=s,
                        name=nm,
                        kind=kd,
                        bought=False,
                        tap_point=tap_p,
                        price=int(c_int),
                        confidence=1.0,
                        norm_rect=norm_r,
                        uncertain=False,
                        inspect_status="confirmed",
                    )
                    new_vis[s] = {
                        "slot": s,
                        "name": nm,
                        "kind": kd,
                        "confidence": 1.0,
                        "uncertain": False,
                        "inspect_status": "confirmed",
                        "norm_rect": norm_r,
                    }
                st.shop_cards = new_cards
                st.shop_slot_visuals = new_vis
                st.uncertain_shop_slots = []
            return

        if "round" in locked:
            st.round_num = int(brain.env.round_num)
            self._last_turn_round = int(brain.env.round_num)
        if "money" in locked:
            st.money = int(brain.env.money)
        if "level" in locked:
            st.level = int(brain.env.level)
        if "hp" in locked:
            st.hp = int(brain.env.hp)
        if "upgrade_cost" in locked:
            st.upgrade_cost = int(brain.env.upgrade_cost)
        if "refresh_cost" in locked:
            st.refresh_cost = int(brain.env.refresh_cost)
        if "free_refreshes" in locked:
            st.free_refreshes = int(brain.env.free_refreshes)
        if "frozen" in locked:
            st.frozen = bool(brain.env.frozen)
        if "deploy_cap" in locked and self._last_rem_deploy_corrected is not None:
            st.remaining_deploy = int(self._last_rem_deploy_corrected)
        if "layers" in locked:
            st.covenant_layers = {k: int(v) for k, v in brain.env.layers.items() if int(v) > 0}
        if "map_id" in locked:
            self.match_map_id = str(brain.env.map_data.map_id)
        if "strategy_id" in locked:
            self.match_strategy_id = str(brain.env.strategy_id or "") or None
        if "avoid_covenants" in locked:
            self.avoid_covenants = set(brain.avoid_covenants)
        if "banned_core" in locked:
            self.match_banned_core = set(brain._match_banned_core)
        if "banned_add" in locked:
            self.match_banned_add = set(brain._match_banned_add)
        if "shop" in locked:
            w = int(getattr(st, "width", 1280) or 1280)
            h = int(getattr(st, "height", 720) or 720)
            eff_theme = str(getattr(st, "theme", "terminal") or "terminal")
            new_cards: dict[int, ShopSlotReading] = {}
            new_vis: dict[int, dict[str, Any]] = {}
            for s, sc in enumerate(brain.env.shop[:6]):
                old_c = st.shop_cards.get(s) if isinstance(getattr(st, "shop_cards", None), dict) else None
                if sc.bought or not sc.name:
                    continue
                norm_r = self.geo.shop_card_norm_rect(s, w, h, theme=eff_theme)
                tap_p = old_c.tap_point if (old_c is not None and old_c.tap_point is not None) else None
                if tap_p is None:
                    tp = self.geo.shop_card_tap(s, w, h, theme=eff_theme)
                    tap_p = (tp.x, tp.y)
                new_cards[s] = ShopSlotReading(
                    slot=s,
                    name=str(sc.name),
                    kind=str(sc.kind),
                    bought=False,
                    tap_point=tap_p,
                    price=int(sc.price),
                    confidence=1.0,
                    norm_rect=norm_r,
                    uncertain=False,
                    inspect_status="confirmed",
                )
                new_vis[s] = {
                    "slot": s,
                    "name": str(sc.name),
                    "kind": str(sc.kind),
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                    "norm_rect": norm_r,
                }
            st.shop_cards = new_cards
            st.shop_slot_visuals = new_vis
            st.uncertain_shop_slots = []

    def apply_memory_override(self, override: dict[str, Any]) -> dict[str, Any]:
        """
        将前端手动纠错或 memory_override.json 传入的记忆补丁原子写入控制器与影子大脑，
        立即刷新 debug/ai_memory_state.json，并加锁防同回合旧 OCR 冲刷。
        """
        from env import GameCatalog, STRAT_META
        from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES

        ref_brain = self._active_brain or (next(iter(self._brains.values())) if self._brains else None)
        catalog = ref_brain.env.catalog if ref_brain is not None else GameCatalog.load(self.data_dir)
        norm = self._normalize_override_payload(
            override,
            valid_operators=catalog.operators,
            valid_equipments=catalog.equipments,
        )
        brain_ovr = norm["brain_ovr"]

        prev_ctrl_ocr_rnd = self._override_ocr_round
        had_round_lock_ctrl = "round" in self._override_locked_fields
        obs_rnd = max(
            int(self._last_observed_ocr_round or 0),
            int(prev_ctrl_ocr_rnd or 0) if had_round_lock_ctrl else 0,
        )
        if obs_rnd <= 0:
            obs_rnd = int(
                getattr(self._last_live_state, "round_num", 0)
                or self._last_turn_round
                or 0
            )
        unlock_all = False
        unlock_fields_set: set[str] = set()
        for clr_key in ("clear_override", "unlock"):
            clr_val = brain_ovr.get(clr_key)
            if isinstance(clr_val, bool):
                if clr_val:
                    unlock_all = True
            elif isinstance(clr_val, str) and clr_val.strip():
                unlock_fields_set.add(clr_val.strip())
            elif isinstance(clr_val, (list, tuple, set, frozenset)):
                for item_u in clr_val:
                    su = str(item_u).strip()
                    if su:
                        unlock_fields_set.add(su)
        if unlock_all:
            self._clear_controller_override_locks(None)
            self._manual_map_id = None
        elif unlock_fields_set:
            self._clear_controller_override_locks(unlock_fields_set)
            if "map_id" in unlock_fields_set:
                self._manual_map_id = None
                self.match_map_id = None
                self._map_vote_counts.clear()

        if "map_id" in brain_ovr:
            mid = str(brain_ovr["map_id"]).strip()
            if mid in catalog.maps:
                if self.match_map_id != mid:
                    self._match_blocked_melee_cells.clear()
                    self._match_blocked_ranged_cells.clear()
                self.match_map_id = mid
                self._manual_map_id = mid
                self._override_locked_fields.add("map_id")
                _safe_print(f"[手动选图] 已实时同步本局地图：{mid} ({catalog.maps[mid].name})")

        if "round" in brain_ovr:
            r_clamped = max(1, min(15, int(brain_ovr["round"])))
            if self._override_ocr_round is None and obs_rnd > 0:
                self._override_ocr_round = int(obs_rnd)
            self._override_round = r_clamped
            self._last_turn_round = r_clamped
            self._last_posture = self._posture_for_round(r_clamped)
            self._override_locked_fields.add("round")

        for sk in ("money", "level", "hp", "upgrade_cost", "refresh_cost", "free_refreshes", "frozen", "deploy_cap"):
            if sk in brain_ovr:
                self._override_locked_fields.add(sk)

        if "strategy_id" in brain_ovr:
            sid = str(brain_ovr["strategy_id"]).strip()
            if sid == "":
                self.match_strategy_id = None
                self._override_locked_fields.add("strategy_id")
            elif sid in STRAT_META or sid in EXTRA_ACTIVE_STRATEGIES:
                self.match_strategy_id = sid
                self._override_locked_fields.add("strategy_id")

        if "avoid_covenants" in brain_ovr:
            core_set = set(catalog.core_covenants)
            parsed_av = self._parse_covenant_container(brain_ovr["avoid_covenants"])
            self.avoid_covenants = {c for c in parsed_av if c in core_set}
            self._override_locked_fields.add("avoid_covenants")

        if "banned_core" in brain_ovr:
            core_set = set(catalog.core_covenants)
            parsed_bc = self._parse_covenant_container(brain_ovr["banned_core"])
            self.match_banned_core = {c for c in parsed_bc if c in core_set}
            self._override_locked_fields.add("banned_core")

        if "banned_add" in brain_ovr:
            add_set = set(catalog.additional_covenants)
            parsed_ba = self._parse_covenant_container(brain_ovr["banned_add"])
            self.match_banned_add = {c for c in parsed_ba if c in add_set}
            self._override_locked_fields.add("banned_add")

        if "layers" in brain_ovr and isinstance(brain_ovr["layers"], dict):
            if brain_ovr.get("layers_replace"):
                self.match_layers.clear()
            for cov_k, cov_v in brain_ovr["layers"].items():
                ck = str(cov_k).strip()
                cv = self._safe_int_val(cov_v)
                if ck in catalog.cov_index and cv is not None:
                    if cv > 0:
                        self.match_layers[ck] = int(cv)
                    else:
                        self.match_layers.pop(ck, None)
            self._override_locked_fields.add("layers")

        if norm["has_board"]:
            self.occupied_board_cells.clear()
            self.board_unit_records.clear()
            self.board_unit_meta.clear()
            self.unit_equipped_items.clear()
            self._inspected_board_sig.clear()
            self._pending_board_verify.clear()
            self._last_verify_issues = {}
            self._last_board_repair_summary = None
            self.summon_board_cells.clear()
            for entry in norm["board_meta_entries"]:
                cell = (int(entry["col"]), int(entry["row"]))
                nm = str(entry["name"])
                eq_names = list(entry["equips"])
                eq_meta_items = list(entry.get("equip_items") or [])
                self.occupied_board_cells.add(cell)
                self.board_unit_records[cell] = nm
                self.board_unit_meta[cell] = {
                    "name": nm,
                    "elite": bool(entry["elite"]),
                    "facing": str(entry["facing"]),
                    "equips": eq_names,
                    "equip_items": eq_meta_items,
                    "source": "override",
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                }
            self._rebuild_unit_equipped_items()
            self._override_locked_fields.add("board")

        if norm["has_bench"]:
            self.live_bench_slots.clear()
            self.live_bench_meta.clear()
            self._last_detected_bench_occ.clear()
            self._last_bench_readings.clear()
            seen_b_slots: set[int] = set()
            for entry in norm["bench_entries"]:
                slot_i = int(entry["slot"])
                nm = str(entry["name"])
                if slot_i in seen_b_slots:
                    continue
                seen_b_slots.add(slot_i)
                self.live_bench_slots.append((slot_i, nm))
                self._last_detected_bench_occ.append(slot_i)
                self.live_bench_meta[slot_i] = {
                    "name": nm,
                    "elite": bool(entry.get("elite", False)),
                    "equips": list(entry.get("equips") or []),
                    "equip_items": list(entry.get("equip_items") or []),
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                    "source": "override",
                }
            st_ref_b = self._last_live_state
            w_b = int(getattr(st_ref_b, "width", 1280) or 1280)
            h_b = int(getattr(st_ref_b, "height", 720) or 720)
            exp_b = bool(getattr(st_ref_b, "shop_expanded", True)) if st_ref_b is not None else True
            self._last_bench_readings = [
                BenchSlotReading(
                    slot=bs_i,
                    occupied=(bs_i in seen_b_slots),
                    name=str((self.live_bench_meta.get(bs_i) or {}).get("name") or ""),
                    elite=(1 if (self.live_bench_meta.get(bs_i) or {}).get("elite") else 0) if bs_i in seen_b_slots else None,
                    confidence=(1.0 if bs_i in seen_b_slots else 0.0),
                    uncertain=False,
                    inspect_status=("confirmed" if bs_i in seen_b_slots else "none"),
                    norm_rect=self.geo.bench_slot_norm_rect(bs_i, w_b, h_b, shop_expanded=exp_b),
                )
                for bs_i in range(10)
            ]
            self._override_locked_fields.add("bench")

        if norm["has_equip"]:
            self._inspected_equip_cache.clear()
            self._last_detected_equip_occ.clear()
            self._equip_inspect_status.clear()
            self._last_equip_readings.clear()
            for entry in norm["equip_entries"]:
                slot_i = int(entry["slot"])
                nm = str(entry["name"])
                role_s = str(entry.get("role") or "any")
                self._last_detected_equip_occ.append(slot_i)
                self._inspected_equip_cache[slot_i] = DetailPanelReading(
                    name=nm,
                    kind="equipment",
                    confidence=1.0,
                    equip_role=role_s,
                    elite=(1 if entry.get("elite") else 0),
                )
                self._equip_inspect_status[slot_i] = "confirmed"
            st_ref_e = self._last_live_state
            w_e = int(getattr(st_ref_e, "width", 1280) or 1280)
            h_e = int(getattr(st_ref_e, "height", 720) or 720)
            exp_e = bool(getattr(st_ref_e, "shop_expanded", True)) if st_ref_e is not None else True
            self._last_equip_readings = [
                EquipSlotReading(
                    slot=eq_i,
                    occupied=(eq_i in self._inspected_equip_cache),
                    occluded=False,
                    name=str(self._inspected_equip_cache[eq_i].name or "") if eq_i in self._inspected_equip_cache else "",
                    kind="equipment",
                    equip_role=str(self._inspected_equip_cache[eq_i].equip_role or "any") if eq_i in self._inspected_equip_cache else "any",
                    confidence=(1.0 if eq_i in self._inspected_equip_cache else 0.0),
                    uncertain=False,
                    inspect_status=("confirmed" if eq_i in self._inspected_equip_cache else "none"),
                    norm_rect=self.geo.equip_slot_norm_rect(eq_i, w_e, h_e, shop_expanded=exp_e),
                )
                for eq_i in range(5)
            ]
            self._override_locked_fields.add("equip_bag")

        if norm["has_shop"]:
            self._shop_inspect_cache.clear()
            self._shop_inspect_status.clear()
            self._inspected_shop_sig = None
            for s_item in norm["shop_entries"]:
                s_i = int(s_item["slot"])
                self._shop_inspect_status[s_i] = "none" if s_item["bought"] else "confirmed"
            self._override_locked_fields.add("shop")

        if norm["remaining_deploy_override"] is not None:
            self._last_rem_deploy_corrected = max(0, int(norm["remaining_deploy_override"]))
            if self._last_live_state is not None:
                self._last_live_state.remaining_deploy = self._last_rem_deploy_corrected
        elif "deploy_cap" in brain_ovr:
            self._last_rem_deploy_corrected = max(
                0, int(brain_ovr["deploy_cap"]) - len(self.occupied_board_cells | set(self.board_unit_records.keys()))
            )
            if self._last_live_state is not None:
                self._last_live_state.remaining_deploy = self._last_rem_deploy_corrected
        elif norm["has_board"] and "deploy_cap" in self._override_locked_fields:
            eff_cap: int | None = None
            if ref_brain is not None:
                eff_cap = int(ref_brain.env.deploy_cap)
            elif isinstance(self._pending_brain_override, dict) and self._pending_brain_override.get("deploy_cap") is not None:
                cap_iv = self._safe_int_val(self._pending_brain_override.get("deploy_cap"))
                if cap_iv is not None:
                    eff_cap = self._clamp_override_scalar("deploy_cap", cap_iv)
            if eff_cap is not None:
                self._last_rem_deploy_corrected = max(
                    0, int(eff_cap) - len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                )
                if self._last_live_state is not None:
                    self._last_live_state.remaining_deploy = self._last_rem_deploy_corrected

        eff_ocr_rnd = int(self._override_ocr_round or obs_rnd or 0)
        summary: dict[str, Any] = {}
        if self._brains or self._active_brain is not None:
            brains_to_sync: list[OnnxStrongholdBrain] = []
            if self._active_brain is not None:
                brains_to_sync.append(self._active_brain)
            for br in self._brains.values():
                if br not in brains_to_sync:
                    brains_to_sync.append(br)
            has_round_in_ovr = ("round" in brain_ovr) or ("round_num" in brain_ovr)
            for idx_b, br in enumerate(brains_to_sync):
                br_had_round_lock = "round" in getattr(br, "_override_locked_fields", ())
                br_prev_ocr = getattr(br, "_override_ocr_round", None)
                br_live_ocr = getattr(br, "_last_live_ocr_round", 0)
                eff_prev_ocr = max(
                    int(br_prev_ocr) if (br_prev_ocr is not None and int(br_prev_ocr) > 0) else 0,
                    int(br_live_ocr) if (br_live_ocr is not None and int(br_live_ocr) > 0) else 0,
                    int(prev_ctrl_ocr_rnd) if (prev_ctrl_ocr_rnd is not None and int(prev_ctrl_ocr_rnd) > 0) else 0,
                    int(self._last_observed_ocr_round or 0),
                )
                round_unlocked_for_br = (not has_round_in_ovr) and (
                    bool(unlock_fields_set & {"round", "round_num"})
                    or (unlock_all and (br_had_round_lock or had_round_lock_ctrl))
                )
                if (
                    (not has_round_in_ovr)
                    and (not round_unlocked_for_br)
                    and "round" not in getattr(br, "_override_locked_fields", ())
                    and obs_rnd > int(getattr(br, "_last_synced_round", 1) or 1)
                ):
                    r_obs = max(1, min(15, int(obs_rnd)))
                    br.env.round_num = r_obs
                    br._last_synced_round = r_obs
                    br._refresh_wave_preview(r_obs)
                res_br = br.apply_memory_override(brain_ovr)
                if (
                    has_round_in_ovr
                    and "round" in getattr(br, "_override_locked_fields", ())
                    and eff_ocr_rnd > 0
                ):
                    br._override_ocr_round = max(
                        int(getattr(br, "_override_ocr_round", 0) or 0),
                        int(eff_ocr_rnd),
                    )
                    if idx_b == 0:
                        res_br["override_round"] = getattr(br, "_override_round", res_br.get("override_round"))
                if round_unlocked_for_br and eff_prev_ocr > 0:
                    r_restore = max(1, min(15, int(eff_prev_ocr)))
                    br.env.round_num = r_restore
                    br._last_synced_round = r_restore
                    br._refresh_wave_preview(r_restore)
                    br._override_ocr_round = None
                    br._override_round = r_restore if br._override_locked_fields else None
                    if idx_b == 0:
                        res_br["round"] = r_restore
                        res_br["override_round"] = br._override_round
                        self._override_round = br._override_round
                        if self._last_turn_round > 0:
                            self._last_turn_round = r_restore
                            self._last_posture = self._posture_for_round(r_restore)
                        if self._last_live_state is not None:
                            self._last_live_state.round_num = r_restore
                        if self._last_observed_ocr_round > 0:
                            self._last_observed_ocr_round = max(self._last_observed_ocr_round, r_restore)
                if idx_b == 0:
                    summary = res_br
            if brains_to_sync:
                lead_brain = brains_to_sync[0]
                self._sync_override_locks_from_brain(lead_brain)
                if self._last_live_state is not None:
                    self._reconcile_live_state_with_locks(self._last_live_state, lead_brain)
                self._last_planned_units = lead_brain.plan_board_deployment(
                    self._last_posture,
                    locked_board=self.board_unit_records,
                )
            self._pending_brain_override = None
        else:
            ovr_items = {k: v for k, v in brain_ovr.items() if k not in ("clear_override", "unlock")}
            if unlock_all:
                self._pending_brain_override = dict(ovr_items) if ovr_items else None
            elif ovr_items:
                if self._pending_brain_override is None:
                    self._pending_brain_override = {}
                self._pending_brain_override.update(ovr_items)
            if self._override_locked_fields:
                if "round" in ovr_items:
                    base_rnd = max(1, min(15, int(ovr_items["round"])))
                elif "round" in self._override_locked_fields and self._override_round is not None:
                    base_rnd = max(1, min(15, int(self._override_round)))
                else:
                    base_rnd = max(1, min(15, int(obs_rnd or 1)))
                self._override_round = base_rnd
            else:
                base_rnd = max(1, min(15, int(obs_rnd or 1)))
            summary = {
                "ok": True,
                "round": base_rnd,
                "locked_fields": sorted(self._override_locked_fields),
                "override_round": self._override_round,
            }

        self._save_ai_memory_snapshot(phase="手动记忆覆盖", min_interval=0.0)
        snap = self.build_ai_memory_snapshot(phase="手动记忆覆盖")
        return {
            **summary,
            "ok": True,
            "locked_fields": sorted(self._override_locked_fields),
            "override_round": self._override_round,
            "shadow": snap["shadow"],
            "ai_memory": snap,
        }

    def load_pending_memory_override(self) -> dict[str, Any] | None:
        """原子认领并消费 debug/memory_override.json 中的覆盖补丁（防并发撕裂与跨回合重复消费）。"""
        p = self._override_path
        if not p.is_file():
            return None
        claim_path = p.with_name(f"{p.stem}.claim.{os.getpid()}.{threading.get_ident()}.json")
        try:
            for attempt in range(3):
                try:
                    os.replace(str(p), str(claim_path))
                    break
                except FileNotFoundError:
                    return None
                except PermissionError:
                    if attempt < 2:
                        time.sleep(0.015)
                    else:
                        return None
            raw_txt = claim_path.read_text(encoding="utf-8")
            claim_path.unlink(missing_ok=True)
            raw = json.loads(raw_txt)
            if not isinstance(raw, dict):
                return None
            return self.apply_memory_override(raw)
        except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError, OverflowError) as exc:
            _safe_print(f"[记忆覆盖警告] 读取 {p.name} 失败并已跳过: {exc}")
            return None
        finally:
            if claim_path.is_file():
                try:
                    claim_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _set_board_unit_meta(
        self,
        cell: tuple[int, int],
        name: str,
        *,
        elite: bool | None = None,
        facing: str | None = None,
        equips: list[str] | None = None,
        equip_items: list[dict[str, Any]] | None = None,
        source: str | None = None,
        confidence: float | None = None,
        uncertain: bool | None = None,
        inspect_status: str | None = None,
    ) -> None:
        prev = dict(self.board_unit_meta.get(cell) or {})
        eff_name = str(name or prev.get("name") or "")
        eff_equips = list(equips if equips is not None else (prev.get("equips") or []))[:2]
        if equip_items is not None:
            eff_eq_items = [
                {"name": str(it.get("name") or "").strip(), "elite": bool(it.get("elite", False))}
                for it in equip_items
                if isinstance(it, dict) and str(it.get("name") or "").strip()
            ][:2]
        elif equips is not None:
            prev_items = [dict(it) for it in (prev.get("equip_items") or []) if isinstance(it, dict)]
            if len(prev_items) == len(eff_equips) and all(
                str(it.get("name") or "") == str(nm) for it, nm in zip(prev_items, eff_equips)
            ):
                eff_eq_items = prev_items[:2]
            else:
                eff_eq_items = []
                for nm in eff_equips:
                    m_idx = next((i for i, it in enumerate(prev_items) if str(it.get("name") or "") == str(nm)), None)
                    if m_idx is not None:
                        matched = prev_items.pop(m_idx)
                        eff_eq_items.append({"name": str(nm), "elite": bool(matched.get("elite", False))})
                    else:
                        eff_eq_items.append({"name": str(nm), "elite": False})
        else:
            eff_eq_items = [
                {"name": str(it.get("name") or "").strip(), "elite": bool(it.get("elite", False))}
                for it in (prev.get("equip_items") or [])
                if isinstance(it, dict) and str(it.get("name") or "").strip()
            ][:2]
        self.board_unit_meta[cell] = {
            "name": eff_name,
            "elite": elite if elite is not None else prev.get("elite"),
            "facing": str(facing if facing is not None else prev.get("facing", "")),
            "equips": eff_equips,
            "equip_items": eff_eq_items,
            "source": str(source if source is not None else prev.get("source", "")),
            "confidence": float(confidence if confidence is not None else prev.get("confidence", 1.0 if eff_name else 0.0)),
            "uncertain": bool(uncertain if uncertain is not None else prev.get("uncertain", False if eff_name else True)),
            "inspect_status": str(inspect_status if inspect_status is not None else prev.get("inspect_status", "none")),
        }

    def _locked_equip_slots(self) -> list[int]:
        """从已锁定覆盖的 _inspected_equip_cache 派生可用装备槽位列表（升序）。"""
        return [
            int(s)
            for s, rd in sorted(self._inspected_equip_cache.items())
            if rd is not None and rd.name and rd.kind != "operator"
        ]

    def _consume_equipped_slot(self, eq_slot: int) -> None:
        """穿装消耗单个槽位后，仅移除该槽缓存与读取占用，绝不整表清零其余锁定装备。"""
        slot_i = int(eq_slot)
        self._inspected_equip_cache.pop(slot_i, None)
        self._equip_inspect_status.pop(slot_i, None)
        self._last_detected_equip_occ = [int(s) for s in self._last_detected_equip_occ if int(s) != slot_i]
        for rd in self._last_equip_readings:
            if int(getattr(rd, "slot", -1)) == slot_i:
                rd.occupied = False
                rd.occluded = False
                rd.name = ""
                rd.kind = "equipment"
                rd.equip_role = "any"
                rd.confidence = 0.0
                rd.uncertain = False
                rd.inspect_status = "none"

    def _locked_bench_slots(self) -> list[int]:
        """从已锁定覆盖的 live_bench_slots 派生当前整备可用槽位列表（去重保序）。"""
        seen: set[int] = set()
        out: list[int] = []
        for bs, bn in self.live_bench_slots:
            if bn:
                si = int(bs)
                if si not in seen:
                    seen.add(si)
                    out.append(si)
        return out

    def _consume_bench_slot(self, bench_slot: int) -> dict[str, Any]:
        """部署或卖出单个整备槽位后，同步移除该槽列表/元数据与读数占用。"""
        slot_i = int(bench_slot)
        self.live_bench_slots = [x for x in self.live_bench_slots if int(x[0]) != slot_i]
        bmeta = self.live_bench_meta.pop(slot_i, {})
        self._last_detected_bench_occ = [int(s) for s in self._last_detected_bench_occ if int(s) != slot_i]
        for rd in self._last_bench_readings:
            if int(getattr(rd, "slot", -1)) == slot_i:
                rd.occupied = False
                rd.name = ""
                rd.elite = None
                rd.confidence = 0.0
                rd.uncertain = False
                rd.inspect_status = "none"
        return bmeta

    def _try_lock_detected_map(
        self,
        det_map: str | None,
        det_sc: float,
        det_gap: float,
        brain: OnnxStrongholdBrain | None = None,
    ) -> tuple[bool, int]:
        """地图多帧投票锁定：高置信度（误差<=12 且 分差>=6）首帧直锁，中等置信度需累计 2 票同图锁定。"""
        mid = str(det_map or "").strip()
        if not mid:
            return False, 0
        high_conf_map = float(det_sc) <= 12.0 and float(det_gap) >= 6.0
        votes = int(self._map_vote_counts.get(mid, 0)) + 1
        self._map_vote_counts[mid] = votes
        if high_conf_map or votes >= 2:
            self.match_map_id = mid
            self._map_vote_counts.clear()
            if brain is not None:
                brain.set_map(mid)
            return True, votes
        return False, votes

    def _reconcile_operator_merge_on_buy(self, unit_name: str) -> bool:
        """
        购入同名干员触发 3 合 1（或「星极」2 合 1）精锐升级时，原地清理被消耗的场上/整备副本，
        防止本地账本残留重复幽灵干员（如 3× 幽灵鲨）并避免 find_hand_change_slot 误记闪烁空槽。
        """
        nm = str(unit_name or "").strip()
        if not nm:
            return False
        try:
            from env import TWO_MERGE_ELITE_OPS
        except Exception:
            TWO_MERGE_ELITE_OPS = frozenset({"星极"})
        need = 1 if nm in TWO_MERGE_ELITE_OPS else 2

        board_copies: list[tuple[int, int]] = []
        for cell in sorted(self.board_unit_records.keys()):
            if str(self.board_unit_records.get(cell) or "") != nm:
                continue
            meta = self.board_unit_meta.get(cell) or {}
            if bool(meta.get("elite", False)):
                continue
            board_copies.append(cell)

        bench_copies: list[int] = []
        seen_b: set[int] = set()
        for bs, bn in self.live_bench_slots:
            si = int(bs)
            if si in seen_b or str(bn or "") != nm:
                continue
            bmeta = self.live_bench_meta.get(si) or {}
            if bool(bmeta.get("elite", False)):
                continue
            seen_b.add(si)
            bench_copies.append(si)

        if len(board_copies) + len(bench_copies) < need:
            return False

        pool: list[tuple[str, Any]] = [("board", c) for c in board_copies] + [("bench", s) for s in bench_copies]
        used = pool[:need]
        keeper_kind, keeper_key = used[0]
        consumed = used[1:]

        merged_equips: list[str] = []
        for kind_i, key_i in used:
            meta_i = (self.board_unit_meta.get(key_i) if kind_i == "board" else self.live_bench_meta.get(key_i)) or {}
            for eq_nm in list(meta_i.get("equips") or []):
                s_eq = str(eq_nm or "").strip()
                if s_eq and len(merged_equips) < 2:
                    merged_equips.append(s_eq)

        consumed_board_cells: list[tuple[int, int]] = []
        for c_kind, c_key in consumed:
            if c_kind == "board":
                self.occupied_board_cells.discard(c_key)
                self.board_unit_records.pop(c_key, None)
                self.board_unit_meta.pop(c_key, None)
                self._inspected_board_sig.pop(c_key, None)
                self._board_empty_fail_rounds.pop(c_key, None)
                consumed_board_cells.append(c_key)
            else:
                self._consume_bench_slot(int(c_key))

        if keeper_kind == "board":
            self._set_board_unit_meta(
                keeper_key,
                nm,
                elite=True,
                equips=merged_equips,
                source="merge_buy",
                confidence=1.0,
                uncertain=False,
                inspect_status="confirmed",
            )
            if consumed_board_cells:
                self._mark_board_cell_operated(keeper_key, nm, op_kind="merge_keep", round_num=self._last_turn_round)
                for c_bc in consumed_board_cells:
                    self._mark_board_cell_operated(c_bc, "", op_kind="merge_vacate", round_num=self._last_turn_round)
            keeper_desc = f"场上({keeper_key[0]},{keeper_key[1]})"
        else:
            prev_bm = dict(self.live_bench_meta.get(int(keeper_key)) or {})
            prev_bm.update(
                {
                    "name": nm,
                    "elite": True,
                    "equips": merged_equips,
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                    "source": "merge_buy",
                }
            )
            self.live_bench_meta[int(keeper_key)] = prev_bm
            keeper_desc = f"整备#{int(keeper_key)}"

        self._rebuild_unit_equipped_items(nm)
        _safe_print(
            f"  [账本合精锐] 「{nm}」触发 {need + 1} 合 1 精锐升级，保留 {keeper_desc}★ 并清理 {len(consumed)} 个被消耗副本"
        )
        return True

    def _infer_equip_role_local(self, eq_name: str, brain: OnnxStrongholdBrain | None = None) -> str:
        """从目录或视觉匹配器快速推断装备定位（special / tank / dps / any）。"""
        fn = getattr(self.vision, "_infer_equip_role", None)
        if callable(fn):
            try:
                role = str(fn(eq_name) or "any")
                if role in ("special", "tank", "dps", "any"):
                    return role
            except Exception:
                pass
        if brain is not None:
            cat = getattr(getattr(brain, "env", None), "catalog", None)
            sp = (getattr(cat, "equipments", {}) or {}).get(eq_name)
            if sp is not None:
                if bool(getattr(sp, "is_coin", False)) or bool(getattr(sp, "is_id_card", False)):
                    return "special"
                n_atk = float(getattr(sp, "n_atk", 0.0) or 0.0)
                n_aspd = float(getattr(sp, "n_aspd", 0.0) or 0.0)
                n_def = float(getattr(sp, "n_def", 0.0) or 0.0)
                n_hp = float(getattr(sp, "n_hp", 0.0) or 0.0)
                dps_s = n_atk + (n_aspd / 100.0 if n_aspd > 2.0 else n_aspd)
                tank_s = n_def + n_hp + int(getattr(sp, "n_block", 0) or 0) * 0.25
                if dps_s > 0 and dps_s >= tank_s:
                    return "dps"
                if tank_s > 0:
                    return "tank"
                return "special"
        return "any"

    def _record_bought_equipment(
        self,
        eq_name: str,
        occ_before: list[int] | set[int],
        occ_after: list[int] | set[int],
        *,
        brain: OnnxStrongholdBrain | None = None,
    ) -> int | None:
        """购入装备后立即写入本地装备账本（含 2 合 1 精锐装备识别），减少对脆弱空砖视觉门限的依赖。"""
        nm = str(eq_name or "").strip()
        if not nm:
            return None
        before_set = {int(s) for s in (occ_before or ()) if 0 <= int(s) <= 4}
        after_set = {int(s) for s in (occ_after or ()) if 0 <= int(s) <= 4}
        new_slots = sorted(after_set - before_set, reverse=True)
        role = self._infer_equip_role_local(nm, brain=brain)

        # 若未新增装备槽且本地已有同名非精锐装备，按 2 合 1 自动升级该槽为精锐装备
        if not new_slots:
            for ex_s in (4, 3, 2, 1, 0):
                ex_rd = self._inspected_equip_cache.get(ex_s)
                if (
                    ex_rd is not None
                    and str(ex_rd.name or "") == nm
                    and str(ex_rd.kind or "equipment") == "equipment"
                    and ex_rd.elite != 1
                ):
                    self._inspected_equip_cache[ex_s] = DetailPanelReading(
                        name=nm,
                        kind="equipment",
                        confidence=1.0,
                        equip_role=(ex_rd.equip_role or role),
                        elite=1,
                    )
                    self._equip_inspect_status[ex_s] = "confirmed"
                    return ex_s

        target_s: int | None = new_slots[0] if new_slots else None
        if target_s is None:
            for cand in (4, 3, 2, 1, 0):
                if cand not in self._inspected_equip_cache and cand not in before_set:
                    target_s = cand
                    break
        if target_s is None:
            for cand in (4, 3, 2, 1, 0):
                if cand not in self._inspected_equip_cache:
                    target_s = cand
                    break
        if target_s is None:
            return None

        self._inspected_equip_cache[target_s] = DetailPanelReading(
            name=nm,
            kind="equipment",
            confidence=1.0,
            equip_role=role,
            elite=0,
        )
        self._equip_inspect_status[target_s] = "confirmed"
        merged_occ = sorted(set(int(s) for s in self._last_detected_equip_occ if 0 <= int(s) <= 4) | {target_s}, reverse=True)
        self._last_detected_equip_occ = merged_occ
        for rd in self._last_equip_readings:
            if int(getattr(rd, "slot", -1)) == target_s:
                rd.occupied = True
                rd.name = nm
                rd.kind = "equipment"
                rd.equip_role = role
                rd.confidence = 1.0
                rd.uncertain = False
                rd.inspect_status = "confirmed"
        return target_s

    def _scan_equip_slots_safe(
        self,
        image: Any,
        *,
        shop_expanded: bool = True,
        k: float = 1.0,
        occupied_bench_slots: list[int] | set[int] | None = None,
    ) -> list[int]:
        """
        优先使用单次 scan_equip_slots(k, occupied_bench_slots) 保留前方整备干员遮挡判定并记录镜头态；
        仅在 detect_occupied_equip_slots 被测试 monkeypatch/重写时走两参兼容分支，且绝不把 occluded=True 改写为 occupied=True。
        """
        self._last_equip_readings_expanded = bool(shop_expanded)
        vision_dict = getattr(self.vision, "__dict__", {}) or {}
        det_is_default = (
            "detect_occupied_equip_slots" not in vision_dict
            and getattr(type(self.vision), "detect_occupied_equip_slots", None)
            is StrongholdVision.detect_occupied_equip_slots
        )
        scan_fn = getattr(self.vision, "scan_equip_slots", None)
        if det_is_default and callable(scan_fn):
            readings = list(
                scan_fn(
                    image,
                    shop_expanded=shop_expanded,
                    k=k,
                    occupied_bench_slots=occupied_bench_slots,
                )
            )
            occ = sorted([int(r.slot) for r in readings if r.occupied and not r.occluded], reverse=True)
            if "equip_bag" not in self._override_locked_fields:
                self._last_equip_readings = readings
            return occ

        occ = list(self.vision.detect_occupied_equip_slots(image, shop_expanded=shop_expanded))
        try:
            if callable(scan_fn):
                readings = list(
                    scan_fn(
                        image,
                        shop_expanded=shop_expanded,
                        k=k,
                        occupied_bench_slots=occupied_bench_slots,
                    )
                )
                occ_set = {int(x) for x in occ}
                filtered_occ: list[int] = []
                occluded_set: set[int] = set()
                for rd in readings:
                    s_i = int(rd.slot)
                    if rd.occluded:
                        rd.occupied = False
                        occluded_set.add(s_i)
                        continue
                    if s_i in occ_set:
                        rd.occupied = True
                        if rd.inspect_status == "none":
                            rd.inspect_status = "uninspected"
                        rd.uncertain = True
                for s_raw in occ:
                    if int(s_raw) not in occluded_set:
                        filtered_occ.append(int(s_raw))
                occ = filtered_occ
                if "equip_bag" not in self._override_locked_fields:
                    self._last_equip_readings = readings
        except Exception:
            pass
        return occ

    def _scan_bench_slots_safe(
        self,
        image: Any,
        *,
        shop_expanded: bool = True,
        k: float = 1.0,
    ) -> list[int]:
        """保留两参 detect_occupied_bench_slots 调用兼容旧 Mock，同时融合 scan_bench_slots 可视化矩形。"""
        occ = list(self.vision.detect_occupied_bench_slots(image, k=k))
        try:
            if hasattr(self.vision, "scan_bench_slots"):
                readings = list(self.vision.scan_bench_slots(image, shop_expanded=shop_expanded, k=k))
                occ_set = set(occ)
                for rd in readings:
                    if rd.slot in occ_set:
                        rd.occupied = True
                        if rd.inspect_status == "none":
                            rd.inspect_status = "uninspected"
                        rd.uncertain = True
                if "bench" not in self._override_locked_fields:
                    self._last_bench_readings = readings
        except Exception:
            pass
        return occ

    def _is_summon_bench_slot(self, slot: int) -> bool:
        """判断指定待部署区槽位是否为干员召唤物/装置（不可出售换钱，不占干员部署人口）。"""
        s_i = int(slot)
        if s_i in self.live_bench_summon_slots:
            return True
        meta = self.live_bench_meta.get(s_i) or {}
        return bool(meta.get("is_summon", False) or meta.get("kind") == "summon")

    def _record_bench_summon(self, slot: int, name: str, *, confidence: float = 1.0) -> None:
        """登记待部署区召唤物槽位，并从真干员列表踢出，防误卖与误占干员部署配额。"""
        s_i = int(slot)
        sname = str(name or "召唤物").strip() or "召唤物"
        meta = (
            self.vision.get_summon_meta(sname)
            if hasattr(self.vision, "get_summon_meta")
            else None
        ) or {
            "name": sname,
            "owners": [],
            "position": "ALL",
            "baseBlock": 0,
            "occupiesCell": True,
            "ownerRangeOnly": False,
            "preferNearOwner": False,
        }
        self.live_bench_summon_slots[s_i] = dict(meta)
        self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs != s_i]
        self.live_bench_meta[s_i] = {
            "name": sname,
            "kind": "summon",
            "is_summon": True,
            "owners": list(meta.get("owners") or []),
            "position": str(meta.get("position") or "ALL"),
            "elite": None,
            "equips": [],
            "confidence": round(float(confidence), 4),
            "uncertain": False,
            "inspect_status": "confirmed",
            "source": "detail_panel_summon",
        }

    def _prune_bench_summons(self, occ_slots: list[int]) -> None:
        """随视觉扫描清理已经离席（已部署/已消失）的待部署区召唤物记录。"""
        occ_set = {int(s) for s in (occ_slots or ())}
        for bs_rm in list(self.live_bench_summon_slots.keys()):
            if bs_rm not in occ_set:
                self.live_bench_summon_slots.pop(bs_rm, None)

    def _sellable_bench_slots(self, occ_slots: list[int]) -> list[int]:
        """过滤掉待部署区召唤物槽位，仅保留真正可出售换钱的干员槽位。"""
        return [int(s) for s in (occ_slots or ()) if not self._is_summon_bench_slot(int(s))]

    def _build_summon_candidate_cells(
        self,
        brain: OnnxStrongholdBrain,
        summon_meta: dict[str, Any],
        used_cells: set[tuple[int, int]],
        safe_fallback_cells: list[tuple[int, int, str]],
    ) -> list[tuple[int, int, str]]:
        """按召唤物地形限制（MELEE/RANGED/ALL）与召唤者邻近偏好筛选合法空棋盘格。"""
        pos = str(summon_meta.get("position") or "ALL").upper()
        owners = set(str(x) for x in (summon_meta.get("owners") or ()))
        prefer_near = bool(summon_meta.get("preferNearOwner", False) or summon_meta.get("ownerRangeOnly", False))
        owner_cells = [cell for cell, nm in self.board_unit_records.items() if nm in owners]

        map_data = getattr(getattr(brain, "env", None), "map_data", None)
        tiles = getattr(map_data, "tiles", {}) or {}
        blocked_all = used_cells | set(self.summon_board_cells.keys())
        scored: list[tuple[float, int, int, str]] = []
        seen_c: set[tuple[int, int]] = set()

        for (col, row), tile in tiles.items():
            if not (0 <= col <= 6 and 0 <= row <= 3):
                continue
            if (col, row) in blocked_all:
                continue
            if not getattr(tile, "deployable", True):
                continue
            is_high = bool(getattr(tile, "is_high", False))
            if pos == "RANGED" and not is_high:
                continue
            if pos == "MELEE" and is_high:
                continue
            dist_score = 0.0
            if owner_cells:
                min_d = min(abs(col - oc) + abs(row - orow) for oc, orow in owner_cells)
                if prefer_near:
                    # 优先召唤者周围 4 格（距离 1）与近邻（距离 2）
                    dist_score = max(0.0, 20.0 - 4.0 * float(min_d))
                    if min_d == 1:
                        dist_score += 8.0
                else:
                    dist_score = max(0.0, 6.0 - float(min_d))
            # 近战阻挡型召唤物偏前排 (col 2..4)，远程/增益型偏后排高台 (col 0..3)
            base_blk = int(summon_meta.get("baseBlock") or 0)
            col_pref = (4.0 - abs(col - 3.0)) if base_blk >= 1 else (3.5 - abs(col - 1.5))
            scored.append((dist_score + col_pref, col, row, "right"))
            seen_c.add((col, row))

        scored.sort(key=lambda x: (x[0], -x[1], -x[2]), reverse=True)
        out = [(c, r, f) for _, c, r, f in scored]
        for fc, fr, ff in safe_fallback_cells:
            if (fc, fr) in blocked_all or (fc, fr) in seen_c:
                continue
            tile = tiles.get((fc, fr))
            if tile is not None:
                is_high = bool(getattr(tile, "is_high", False))
                if (pos == "RANGED" and not is_high) or (pos == "MELEE" and is_high):
                    continue
            out.append((fc, fr, ff))
            seen_c.add((fc, fr))
        return out

    def _deploy_bench_summons(
        self,
        actor: NativeMaaActions | None,
        brain: OnnxStrongholdBrain,
        *,
        safe_fallback_cells: list[tuple[int, int, str]],
        cur_occ: list[int],
        shop_expanded: bool,
        dry_run: bool = False,
        ensure_expanded_and_scan_fn: Any = None,
        max_summons: int = 3,
    ) -> tuple[int, bool, list[int]]:
        """
        免费部署待部署区干员召唤物（不消耗干员部署上限，既释放整备区防满手牌死锁又白嫖破甲/套盾/阻挡）：
          - 仅处理已确认为召唤物的槽位（self.live_bench_summon_slots）；
          - 部署成功写入独立占格表 self.summon_board_cells（绝不写入真干员 board_unit_records 污染部署人口）；
          - 弹回最多换格试 2 次，绝不把召唤物弹回拉入真干员地形黑名单。
        """
        cur_exp = bool(shop_expanded)
        occ_now = list(cur_occ)
        if dry_run or actor is None or getattr(actor, "dry_run", False) or not self.live_bench_summon_slots:
            return 0, cur_exp, occ_now
        deployed_cnt = 0
        for s_slot, smeta in list(sorted(self.live_bench_summon_slots.items(), reverse=True)):
            if deployed_cnt >= max_summons:
                break
            if occ_now and s_slot not in occ_now:
                self.live_bench_summon_slots.pop(s_slot, None)
                continue
            sname = str(smeta.get("name") or "召唤物")
            cands = self._build_summon_candidate_cells(
                brain,
                smeta,
                set(self.occupied_board_cells),
                safe_fallback_cells,
            )
            if not cands:
                continue
            placed_ok = False
            for try_i, (tc, tr, tf) in enumerate(cands[:2]):
                _safe_print(
                    f"    -> [召唤物免费部署] 整备#{s_slot} ({sname}) -> 棋盘({tc},{tr}) 朝向={tf}"
                    + (f" [换格重试#{try_i}]" if try_i > 0 else "")
                )
                actor.deploy_from_bench(
                    s_slot,
                    tc,
                    tr,
                    tf,
                    shop_expanded=cur_exp,
                    unit_name=sname,
                )
                if ensure_expanded_and_scan_fn is not None:
                    cur_exp, after_occ = ensure_expanded_and_scan_fn(last_deploy=(tc, tr, tf))
                    if after_occ is not None and ((s_slot not in after_occ) or (len(after_occ) < len(occ_now))):
                        occ_now = list(after_occ)
                        self.summon_board_cells[(tc, tr)] = sname
                        self.live_bench_summon_slots.pop(s_slot, None)
                        self.live_bench_meta.pop(s_slot, None)
                        deployed_cnt += 1
                        placed_ok = True
                        break
                else:
                    occ_now = [x for x in occ_now if x != s_slot]
                    self.summon_board_cells[(tc, tr)] = sname
                    self.live_bench_summon_slots.pop(s_slot, None)
                    self.live_bench_meta.pop(s_slot, None)
                    deployed_cnt += 1
                    placed_ok = True
                    break
            if not placed_ok:
                _safe_print(f"    [召唤物留待] 整备#{s_slot} ({sname}) 暂未找到可放格（可能受召唤者范围限制），保留并跳过误卖")
        return deployed_cnt, cur_exp, occ_now

    def _mark_board_cell_operated(
        self,
        cell: tuple[int, int],
        expected_name: str,
        *,
        op_kind: str,
        round_num: int = 0,
    ) -> None:
        """登记本回合操作过的棋盘格及预期干员名（空串表示预期清空），供回合结束点格回核。"""
        c_key = (int(cell[0]), int(cell[1]))
        self._pending_board_verify[c_key] = {
            "expected_name": str(expected_name or "").strip(),
            "op_kind": str(op_kind or "deploy"),
            "round": int(round_num or self._last_turn_round or 0),
        }

    def _verify_operated_board_cells(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions | None,
        image: Any,
        *,
        shop_expanded: bool,
        round_num: int = 0,
        brain: OnnxStrongholdBrain | None = None,
        remaining_deploy: int | None = None,
        allow_fallback_last_rem: bool = True,
        max_cells: int = 10,
    ) -> dict[str, int]:
        """
        回合末/跨回合摆阵回核：仅单击最近有操作记忆的棋盘格（部署/换人/撤移/前压/三合），
        比对详情栏实测干员名与预期记忆；若一致则确认，若名字不符/实为空格/撤移未生效则自动纠偏账本与影子阵容。
        """
        stats = {
            "checked": 0,
            "matched": 0,
            "corrected": 0,
            "emptied": 0,
            "restored": 0,
            "uncertain": 0,
        }
        issues: dict[str, Any] = {
            "round": int(round_num),
            "emptied": [],
            "restored": [],
            "corrected": [],
            "uncertain": [],
        }
        if not self._pending_board_verify or actor is None or getattr(actor, "dry_run", False):
            self._last_verify_issues = issues
            return stats
        if (
            context is None
            and getattr(self.vision, "_custom_ocr_fn", None) is None
            and "inspect_point_via_detail" not in self.__dict__
        ):
            self._last_verify_issues = issues
            return stats
        if "board" in self._override_locked_fields:
            self._pending_board_verify.clear()
            self._last_verify_issues = issues
            return stats
        mc = self.read_manual_control()
        if not mc.get("click_inspect_uncertain", True) or mc.get("paused", False):
            self._last_verify_issues = issues
            return stats

        targets = sorted(self._pending_board_verify.items())[: max(1, int(max_cells))]
        eff_rem = remaining_deploy
        if eff_rem is None and allow_fallback_last_rem and self._last_live_state is not None:
            eff_rem = getattr(self._last_live_state, "remaining_deploy", None)

        for cell, op_info in targets:
            col, row = cell
            expected_nm = str(op_info.get("expected_name") or "").strip()
            op_kind = str(op_info.get("op_kind") or "deploy")
            tap_pt = self.geo.board_cell_point(
                col,
                row,
                actor.w,
                actor.h,
                shop_expanded=shop_expanded,
                is_drag_start=False,
            )
            rd = self.inspect_point_via_detail(
                context,
                controller,
                actor,
                tap_pt,
                expected_kind="operator",
                before_image=image,
                shop_expanded=shop_expanded,
                label=f"回核场上({col},{row})",
            )
            # 若预期有干员但首次点击未弹出任何详情栏（panel_opened=False），补点一次防动画吞点击误判空位
            if expected_nm and (not (rd.name and rd.kind == "operator")) and (rd.panel_opened is False):
                if hasattr(actor, "_sleep"):
                    actor._sleep(180)
                rd_retry = self.inspect_point_via_detail(
                    context,
                    controller,
                    actor,
                    tap_pt,
                    expected_kind="operator",
                    before_image=image,
                    shop_expanded=shop_expanded,
                    label=f"回核复点场上({col},{row})",
                )
                if rd_retry.name or rd_retry.panel_opened is not None:
                    rd = rd_retry

            stats["checked"] += 1
            prev_meta = dict(self.board_unit_meta.get(cell) or {})
            got_op = bool(rd.name and rd.kind == "operator")
            got_summon = bool(rd.kind == "summon")

            if expected_nm:
                if got_op and rd.name:
                    self.summon_board_cells.pop(cell, None)
                    elite_val = bool(rd.elite == 1) if rd.elite is not None else prev_meta.get("elite")
                    eq_list = list(rd.equips) if rd.equips else list(prev_meta.get("equips") or [])
                    self.occupied_board_cells.add(cell)
                    self.board_unit_records[cell] = rd.name
                    self._set_board_unit_meta(
                        cell,
                        rd.name,
                        elite=elite_val,
                        facing=str(prev_meta.get("facing") or "right"),
                        equips=eq_list,
                        source="post_turn_verify",
                        confidence=float(rd.confidence),
                        uncertain=False,
                        inspect_status="confirmed",
                    )
                    self._rebuild_unit_equipped_items(rd.name)
                    self._board_empty_fail_rounds.pop(cell, None)
                    all_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                    self._inspected_board_sig[cell] = (int(round_num), all_cnt, rd.name, "confirmed")
                    self._pending_board_verify.pop(cell, None)
                    if rd.name == expected_nm:
                        stats["matched"] += 1
                        if brain is not None and hasattr(brain, "sync_verified_board_cell"):
                            brain.sync_verified_board_cell(
                                old_name=expected_nm,
                                new_name=rd.name,
                                elite=elite_val,
                                equips=eq_list,
                            )
                        _safe_print(f"  [摆阵回核·一致] 场上({col},{row}) 确认「{rd.name}」({op_kind})")
                    else:
                        stats["corrected"] += 1
                        issues["corrected"].append(
                            {
                                "cell": cell,
                                "expected_name": expected_nm,
                                "actual_name": rd.name,
                                "op_kind": op_kind,
                            }
                        )
                        self._rebuild_unit_equipped_items(expected_nm)
                        if brain is not None and hasattr(brain, "sync_verified_board_cell"):
                            brain.sync_verified_board_cell(
                                old_name=expected_nm,
                                new_name=rd.name,
                                elite=elite_val,
                                equips=eq_list,
                                bounce_to_bench=(op_kind in ("deploy", "swap")),
                            )
                        _safe_print(
                            f"  [摆阵回核·纠正] 场上({col},{row}) 预期「{expected_nm}」≠ 实机「{rd.name}」({op_kind})，已修正账本与影子阵容"
                        )
                elif got_summon:
                    # 实机该格站的是干员召唤物（不计入真干员部署上限，但占据该地砖）-> 记入 summon_board_cells 并清理幽灵真干员！
                    s_nm = str(rd.name or "召唤物")
                    self.summon_board_cells[cell] = s_nm
                    self.occupied_board_cells.discard(cell)
                    self.board_unit_records.pop(cell, None)
                    self.board_unit_meta.pop(cell, None)
                    self._inspected_board_sig.pop(cell, None)
                    self._board_empty_fail_rounds.pop(cell, None)
                    self._rebuild_unit_equipped_items(expected_nm)
                    self._pending_board_verify.pop(cell, None)
                    if brain is not None and hasattr(brain, "sync_verified_board_cell"):
                        brain.sync_verified_board_cell(
                            old_name=expected_nm,
                            new_name="",
                            bounce_to_bench=(op_kind in ("deploy", "swap")),
                        )
                    stats["emptied"] += 1
                    issues["emptied"].append(
                        {
                            "cell": cell,
                            "expected_name": expected_nm,
                            "op_kind": op_kind,
                        }
                    )
                    _safe_print(
                        f"  [摆阵回核·召唤物占格] 场上({col},{row}) 预期真干员「{expected_nm}」，但实机为召唤物「{s_nm}」，已归档召唤物格并释放真干员记账"
                    )
                else:
                    fail_rounds = self._board_empty_fail_rounds.setdefault(cell, set())
                    fail_rounds.add(int(round_num))
                    cur_board_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                    overcount = False
                    if eff_rem is not None and brain is not None:
                        deploy_cap = int(getattr(getattr(brain, "env", None), "deploy_cap", 0) or 0)
                        if deploy_cap > 0:
                            hud_deployed = max(0, deploy_cap - max(0, int(eff_rem)))
                            overcount = cur_board_cnt > hud_deployed
                    confirmed_empty = (rd.panel_opened is False) or overcount or (len(fail_rounds) >= 2)
                    if confirmed_empty:
                        self.occupied_board_cells.discard(cell)
                        self.board_unit_records.pop(cell, None)
                        self.board_unit_meta.pop(cell, None)
                        self._inspected_board_sig.pop(cell, None)
                        self._board_empty_fail_rounds.pop(cell, None)
                        self._rebuild_unit_equipped_items(expected_nm)
                        self._pending_board_verify.pop(cell, None)
                        if brain is not None and hasattr(brain, "sync_verified_board_cell"):
                            brain.sync_verified_board_cell(
                                old_name=expected_nm,
                                new_name="",
                                bounce_to_bench=(op_kind in ("deploy", "swap")),
                            )
                        stats["emptied"] += 1
                        issues["emptied"].append(
                            {
                                "cell": cell,
                                "expected_name": expected_nm,
                                "op_kind": op_kind,
                            }
                        )
                        reason = (
                            "二次点格无详情栏"
                            if (rd.panel_opened is False)
                            else ("人口超记" if overcount else f"连续 {len(fail_rounds)} 回合空点")
                        )
                        _safe_print(
                            f"  [摆阵回核·空位纠正] 场上({col},{row}) 预期「{expected_nm}」但实机为空({reason})，已清理幽灵占格并同步影子阵容"
                        )
                    else:
                        self._set_board_unit_meta(
                            cell,
                            expected_nm,
                            elite=prev_meta.get("elite"),
                            facing=str(prev_meta.get("facing") or "right"),
                            equips=list(prev_meta.get("equips") or []),
                            source=str(prev_meta.get("source") or op_kind),
                            confidence=float(rd.confidence),
                            uncertain=True,
                            inspect_status="failed",
                        )
                        all_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                        self._inspected_board_sig[cell] = (int(round_num), all_cnt, expected_nm, "failed")
                        self._pending_board_verify.pop(cell, None)
                        stats["uncertain"] += 1
                        issues["uncertain"].append(
                            {
                                "cell": cell,
                                "expected_name": expected_nm,
                                "op_kind": op_kind,
                            }
                        )
                        _safe_print(
                            f"  [摆阵回核·待复核] 场上({col},{row}) 预期「{expected_nm}」未解析出名称，已标疑留待下回合复核"
                        )
            else:
                if got_op and rd.name:
                    elite_val = bool(rd.elite == 1) if rd.elite is not None else prev_meta.get("elite")
                    eq_list = list(rd.equips) if rd.equips else list(prev_meta.get("equips") or [])
                    self.occupied_board_cells.add(cell)
                    self.board_unit_records[cell] = rd.name
                    self._set_board_unit_meta(
                        cell,
                        rd.name,
                        elite=elite_val,
                        facing=str(prev_meta.get("facing") or "right"),
                        equips=eq_list,
                        source="post_turn_verify",
                        confidence=float(rd.confidence),
                        uncertain=False,
                        inspect_status="confirmed",
                    )
                    self._rebuild_unit_equipped_items(rd.name)
                    self._board_empty_fail_rounds.pop(cell, None)
                    all_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                    self._inspected_board_sig[cell] = (int(round_num), all_cnt, rd.name, "confirmed")
                    self._pending_board_verify.pop(cell, None)
                    if brain is not None and hasattr(brain, "sync_verified_board_cell"):
                        brain.sync_verified_board_cell(
                            old_name="",
                            new_name=rd.name,
                            elite=elite_val,
                            equips=eq_list,
                        )
                    stats["restored"] += 1
                    issues["restored"].append(
                        {
                            "cell": cell,
                            "actual_name": rd.name,
                            "op_kind": op_kind,
                        }
                    )
                    _safe_print(
                        f"  [摆阵回核·占格恢复] 场上({col},{row}) 预期已清空({op_kind})，但实机仍为「{rd.name}」，已恢复账本记录"
                    )
                else:
                    if got_summon:
                        self.summon_board_cells[cell] = str(rd.name or "召唤物")
                    self.occupied_board_cells.discard(cell)
                    self.board_unit_records.pop(cell, None)
                    self.board_unit_meta.pop(cell, None)
                    self._inspected_board_sig.pop(cell, None)
                    self._board_empty_fail_rounds.pop(cell, None)
                    self._pending_board_verify.pop(cell, None)
                    stats["matched"] += 1
                    _safe_print(
                        f"  [摆阵回核·一致] 场上({col},{row}) 确认真干员已清空({op_kind})"
                        + (f"（现为召唤物「{rd.name or '召唤物'}」）" if got_summon else "")
                    )

        self._last_verify_issues = issues
        self._last_board_verify_summary = {"round": int(round_num), **stats}
        if stats["checked"] > 0:
            _safe_print(
                f"  [摆阵回核完成] R{int(round_num)} 共核对 {stats['checked']} 格 | "
                f"一致={stats['matched']} 纠正={stats['corrected']} 空位清理={stats['emptied']} "
                f"占格恢复={stats['restored']} 待复核={stats['uncertain']}"
            )
        return stats

    def _repair_after_board_verify(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions | None,
        brain: OnnxStrongholdBrain,
        *,
        verify_stats: dict[str, int] | None,
        chosen_posture: str,
        focus_fac: str | None,
        safe_fallback_cells: list[tuple[int, int, str]],
        shop_expanded: bool,
        ui_scale: float = 1.0,
        round_num: int = 0,
        dry_run: bool = False,
        capture_fn: Any = None,
        ensure_expanded_and_scan_fn: Any = None,
        max_repairs: int = 2,
    ) -> tuple[dict[str, int], bool, list[int]]:
        """
        实机回核异常主动修复闭环（有界防死循环：每回合最多 1 轮修复、最多执行 max_repairs=2 次实机操作）：
          1. 补部署（空位纠正 emptied>0 或实机 HUD 剩余可放>0 且整备区有人）：避开刚失败格位，从整备区重拖高优干员上场；
          2. 补换人（占格恢复 restored 中含 vacate 且满员）：若原弱势干员撤卖失败仍占格且整备区有更强同定位替补，重试撤卖并验位后换上；
          3. 错人纠正（名字纠正 corrected 中实机误上弱卡且预期强卡仍在整备区、同定位分差>=15 且不拆唯一医疗）：撤回/卖掉误上卡换回目标干员；
          4. 修复完成后自动再触发一次针对新修复格位的 `_verify_operated_board_cells` 闭环复核并同步影子阵容。
        """
        repair_stats = {
            "triggered": 0,
            "redeployed": 0,
            "reswapped": 0,
            "fixed_wrong": 0,
            "reverified": 0,
        }
        cur_exp = bool(shop_expanded)
        cur_occ = list(self._last_detected_bench_occ)
        if dry_run or actor is None or getattr(actor, "dry_run", False):
            return repair_stats, cur_exp, cur_occ
        locked = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
        if "board" in locked:
            return repair_stats, cur_exp, cur_occ
        mc = self.read_manual_control()
        if mc.get("paused", False):
            return repair_stats, cur_exp, cur_occ
        rnd_i = int(round_num or self._last_turn_round or 0)
        if rnd_i > 0 and self._board_repair_done_round == rnd_i:
            return repair_stats, cur_exp, cur_occ

        v_st = verify_stats or {}
        issues = dict(self._last_verify_issues or {})
        emptied_list = list(issues.get("emptied") or [])
        restored_list = list(issues.get("restored") or [])
        corrected_list = list(issues.get("corrected") or [])
        has_verify_issue = bool(
            v_st.get("emptied", 0)
            or v_st.get("restored", 0)
            or v_st.get("corrected", 0)
            or emptied_list
            or restored_list
            or corrected_list
        )

        def _cap() -> Any:
            if capture_fn is not None:
                return capture_fn()
            if controller is not None:
                return controller.post_screencap().wait().get()
            return None

        def _scan_live() -> tuple[bool, list[int]]:
            nonlocal cur_exp
            if ensure_expanded_and_scan_fn is not None:
                exp_v, occ_v = ensure_expanded_and_scan_fn()
                cur_exp = bool(exp_v)
                return cur_exp, list(occ_v or [])
            fr = _cap()
            if fr is None or getattr(fr, "size", 0) == 0:
                return cur_exp, list(cur_occ)
            if "bench" in locked:
                return cur_exp, self._locked_bench_slots()
            return cur_exp, list(self._scan_bench_slots_safe(fr, shop_expanded=cur_exp, k=ui_scale))

        live_frame = _cap()
        has_visual = bool(
            live_frame is not None
            and getattr(live_frame, "size", 0) > 0
            and (int(live_frame.max()) - int(live_frame.min())) >= 8
        )
        # 无回核异常且画面为纯黑 mock 帧时跳过，零干扰常规单测
        if (not has_verify_issue) and (not has_visual):
            return repair_stats, cur_exp, cur_occ

        hud_rem: int | None = None
        if live_frame is not None and getattr(live_frame, "size", 0) > 0:
            try:
                st_live = self.vision.read_state(context, live_frame, read_shop=True, k=ui_scale)
                hud_rem = st_live.remaining_deploy
                if st_live.shop_expanded:
                    cur_exp = True
            except Exception:
                hud_rem = None
        if hud_rem == 8 and len(self.occupied_board_cells) >= 5:
            hud_rem = 0 if len(self.occupied_board_cells) >= 7 else max(0, 8 - len(self.occupied_board_cells))

        cur_exp, scanned_occ = _scan_live()
        if scanned_occ:
            cur_occ = scanned_occ
        elif "bench" in locked:
            cur_occ = self._locked_bench_slots()
        elif not has_visual:
            cur_occ = [bs for bs, _ in self.live_bench_slots]

        silent_missing_deploy = bool(
            has_visual
            and hud_rem is not None
            and hud_rem > 0
            and (cur_occ or self.live_bench_slots)
        )
        if (not has_verify_issue) and (not silent_missing_deploy):
            return repair_stats, cur_exp, cur_occ

        self._board_repair_done_round = rnd_i
        repair_stats["triggered"] = 1
        _safe_print(
            f"  [实机异常自修启动] R{rnd_i} 回核偏差(空位={len(emptied_list)} 占格恢复={len(restored_list)} 纠正={len(corrected_list)}) "
            f"| 实机剩余可放={hud_rem} | 整备占用={cur_occ}"
        )

        # 人口少记校准：HUD 明示可放=0 但账本少于上限时锁死剩余可放，避免误把满员当空位乱拖
        deploy_cap = int(getattr(getattr(brain, "env", None), "deploy_cap", 0) or 0)
        cur_board_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
        if hud_rem == 0 and deploy_cap > 0 and cur_board_cnt < deploy_cap:
            self._last_rem_deploy_corrected = 0
            _safe_print(
                f"    [自修·人口校准] 实机 HUD 剩余可放=0 但账本仅记 {cur_board_cnt}/{deploy_cap} 人，已同步满员状态防盲拖"
            )

        # 若发生过上错干员（整备区队列移位）或存在未知整备格，先重对齐整备区真名再修复
        bench_locked = "bench" in locked
        if cur_occ and not bench_locked:
            occ_set_now = set(cur_occ)
            self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs in occ_set_now]
            self._prune_bench_summons(cur_occ)
            for bs_rm in list(self.live_bench_meta.keys()):
                if bs_rm not in occ_set_now:
                    self.live_bench_meta.pop(bs_rm, None)
            if mc.get("click_inspect_uncertain", True) and cur_exp and (
                context is not None
                or getattr(self.vision, "_custom_ocr_fn", None) is not None
                or "inspect_point_via_detail" in self.__dict__
            ):
                known_bs = {bs for bs, bn in self.live_bench_slots if bn} | set(self.live_bench_summon_slots.keys())
                unk_bs = [s for s in cur_occ if s not in known_bs][:3]
                if corrected_list and not unk_bs:
                    # 发生错人后抽检最右侧最多 2 格确认队列最新归属，防止二次抓错
                    unk_bs = [s for s in cur_occ if not self._is_summon_bench_slot(s)][:2]
                for u_s in unk_bs:
                    b_pt = self.geo.bench_slot_point(u_s, actor.w, actor.h, shop_expanded=True, k=ui_scale)
                    rd_b = self.inspect_point_via_detail(
                        context,
                        controller,
                        actor,
                        b_pt,
                        expected_kind="operator",
                        before_image=live_frame,
                        shop_expanded=True,
                        label=f"自修查整备#{u_s}",
                    )
                    if rd_b.kind == "summon":
                        self._record_bench_summon(u_s, rd_b.name or "召唤物", confidence=float(rd_b.confidence))
                        _safe_print(f"    [自修·召唤物识别] 整备#{u_s} 为召唤物「{rd_b.name or '召唤物'}」，已与真干员隔离")
                    elif rd_b.name and rd_b.kind == "operator":
                        self.live_bench_summon_slots.pop(u_s, None)
                        self.live_bench_slots = [x for x in self.live_bench_slots if x[0] != u_s]
                        self.live_bench_slots.append((u_s, rd_b.name))
                        self.live_bench_meta[u_s] = {
                            "name": rd_b.name,
                            "elite": (bool(rd_b.elite == 1) if rd_b.elite is not None else None),
                            "equips": list(rd_b.equips or []),
                            "confidence": round(float(rd_b.confidence), 4),
                            "uncertain": False,
                            "inspect_status": "confirmed",
                            "source": "verify_repair",
                        }

        def _bench_name_of(slot_i: int) -> str:
            for bs, bn in reversed(self.live_bench_slots):
                if bs == slot_i and bn:
                    return bn
            return ""

        planned_rep = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
        repairs_done = 0
        repair_skipped_slots: set[int] = set()

        # ── 修复分支 1：补部署（实机有空部署位 OR 回核清空了幽灵/失败部署格且非确认满员）──
        need_redeploy = (
            (hud_rem is not None and hud_rem > 0)
            or (hud_rem is None and len(emptied_list) > 0)
        )
        if need_redeploy and cur_occ and repairs_done < max_repairs:
            slots_to_fill = min(
                int(hud_rem) if (hud_rem is not None and hud_rem > 0) else len(emptied_list),
                max_repairs - repairs_done,
            )
            failed_empty_cells = {
                tuple(item["cell"])
                for item in emptied_list
                if item.get("cell") is not None
            }
            priority_names = {
                str(item.get("expected_name") or "").strip()
                for item in emptied_list
                if item.get("expected_name")
            }
            for _fi in range(slots_to_fill):
                if repairs_done >= max_repairs:
                    break
                avail_s = [s for s in cur_occ if s not in repair_skipped_slots and not self._is_summon_bench_slot(s)]
                if not avail_s:
                    break
                need_h = not self._board_has_healer(brain)
                avail_s.sort(
                    key=lambda s: (
                        1 if _bench_name_of(s) in priority_names else 0,
                        self._unit_deploy_priority(brain, _bench_name_of(s), focus_fac, need_healer=need_h),
                        s,
                    ),
                    reverse=True,
                )
                r_slot = avail_s[0]
                r_name = _bench_name_of(r_slot)
                r_spec = brain.env.catalog.operators.get(r_name)
                r_melee = r_spec.is_melee if r_spec is not None else None
                blk_r = (
                    self._match_blocked_ranged_cells
                    if r_melee is False
                    else (self._match_blocked_melee_cells | self._match_blocked_ranged_cells)
                )
                # 优先避开本回合刚刚回核确认落空的格位及召唤物占格，若其余无合法格再退回尝试一次
                cands_rep = self._build_unit_candidate_cells(
                    brain,
                    r_name,
                    planned_rep,
                    set(self.occupied_board_cells) | set(self.summon_board_cells.keys()) | blk_r | failed_empty_cells,
                    safe_fallback_cells,
                )
                if not cands_rep and failed_empty_cells:
                    cands_rep = self._build_unit_candidate_cells(
                        brain,
                        r_name,
                        planned_rep,
                        set(self.occupied_board_cells) | set(self.summon_board_cells.keys()) | blk_r,
                        safe_fallback_cells,
                    )
                dep_ok = False
                dep_cell: tuple[int, int] | None = None
                dep_facing = "right"
                for tc, tr, tf in cands_rep[:3]:
                    _safe_print(
                        f"    -> [自修补部署] 整备#{r_slot} ({r_name or f'槽#{r_slot}'}) -> 棋盘({tc},{tr}) 朝向={tf}"
                    )
                    actor.deploy_from_bench(
                        r_slot,
                        tc,
                        tr,
                        tf,
                        shop_expanded=cur_exp,
                        unit_name=(r_name or f"整备#{r_slot}"),
                    )
                    cur_exp, after_occ_r = _scan_live()
                    if bench_locked or (r_slot not in after_occ_r) or (len(after_occ_r) < len(cur_occ)):
                        cur_occ = [s for s in after_occ_r if s != r_slot] if bench_locked else after_occ_r
                        self.occupied_board_cells.add((tc, tr))
                        if r_name:
                            self.board_unit_records[(tc, tr)] = r_name
                        bmeta_r = self._consume_bench_slot(r_slot)
                        self._set_board_unit_meta(
                            (tc, tr),
                            r_name,
                            elite=bmeta_r.get("elite"),
                            facing=tf,
                            equips=list(bmeta_r.get("equips") or []),
                            equip_items=(
                                list(bmeta_r.get("equip_items") or [])
                                if bmeta_r.get("equip_items") is not None
                                else None
                            ),
                            source="verify_repair",
                            confidence=(1.0 if r_name else 0.0),
                            uncertain=(not bool(r_name)),
                            inspect_status=("none" if r_name else "uninspected"),
                        )
                        if r_name:
                            self._mark_board_cell_operated(
                                (tc, tr),
                                r_name,
                                op_kind="repair_deploy",
                                round_num=rnd_i,
                            )
                            if bmeta_r.get("equips"):
                                self._rebuild_unit_equipped_items(r_name)
                        dep_ok = True
                        dep_cell = (tc, tr)
                        dep_facing = tf
                        break
                if dep_ok:
                    repairs_done += 1
                    repair_stats["redeployed"] += 1
                    if hud_rem is not None:
                        hud_rem = max(0, hud_rem - 1)
                else:
                    repair_skipped_slots.add(r_slot)
                    # 补部署全部弹回时立刻复查 HUD 剩余可放，若实机已 0 立刻熔断不再撞墙
                    chk_f = _cap()
                    if chk_f is not None and getattr(chk_f, "size", 0) > 0:
                        try:
                            chk_s = self.vision.read_state(context, chk_f, read_shop=True, k=ui_scale)
                            if chk_s.remaining_deploy == 0:
                                hud_rem = 0
                                _safe_print("    [自修熔断] 复检确认实机剩余可放=0，停止继续补部署")
                                break
                        except Exception:
                            pass

        # ── 修复分支 2：撤卖失败重试换人（预期清空 vacate 的弱势干员实机仍在场上且满员）──
        if repairs_done < max_repairs and (hud_rem is None or hud_rem == 0) and cur_occ:
            vacate_restored = [
                item
                for item in restored_list
                if str(item.get("op_kind") or "") == "vacate"
                and item.get("cell") in self.board_unit_records
            ]
            for item in vacate_restored:
                if repairs_done >= max_repairs:
                    break
                out_cell = tuple(item["cell"])
                out_name = str(self.board_unit_records.get(out_cell) or item.get("actual_name") or "").strip()
                out_spec = brain.env.catalog.operators.get(out_name)
                if not out_name or out_spec is None:
                    continue
                healer_cnt = sum(
                    1
                    for nm in self.board_unit_records.values()
                    if (sp := brain.env.catalog.operators.get(nm)) is not None and sp.is_healer
                )
                out_score = self._unit_deploy_priority(brain, out_name, focus_fac, need_healer=False)
                # 找同定位显著更强且不拆唯一医疗的整备替补
                sub_cands: list[tuple[float, int, str]] = []
                for bs, bn in self.live_bench_slots:
                    if not bn or bs in repair_skipped_slots or (cur_occ and bs not in cur_occ):
                        continue
                    sp_in = brain.env.catalog.operators.get(bn)
                    if sp_in is None or sp_in.is_melee != out_spec.is_melee:
                        continue
                    if out_spec.is_healer and healer_cnt <= 1 and not sp_in.is_healer:
                        continue
                    sc_in = self._unit_deploy_priority(brain, bn, focus_fac, need_healer=(not self._board_has_healer(brain)))
                    if bn != out_name and (sc_in - out_score) >= 10.0:
                        sub_cands.append((sc_in, bs, bn))
                if not sub_cands:
                    continue
                sub_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                in_sc, in_slot, in_name = sub_cands[0]
                oc, orow = out_cell
                _safe_print(
                    f"    -> [自修补换人] 场上({oc},{orow})「{out_name}」此前撤卖未生效，重试售出并换上整备#{in_slot}「{in_name}」"
                )
                actor.sell_board_unit(oc, orow, shop_expanded=cur_exp, unit_name=out_name)
                # 校验卖后是否真腾出空位
                chk_sf = _cap()
                sell_ok = True
                if chk_sf is not None and getattr(chk_sf, "size", 0) > 0:
                    try:
                        chk_ss = self.vision.read_state(context, chk_sf, read_shop=True, k=ui_scale)
                        if chk_ss.remaining_deploy == 0:
                            sell_ok = False
                            _safe_print(f"    [自修·撤卖仍未腾位] 重试售出({oc},{orow})后可放仍为 0，放弃本次补换防撞墙")
                    except Exception:
                        pass
                if not sell_ok:
                    continue
                self.occupied_board_cells.discard(out_cell)
                self.board_unit_records.pop(out_cell, None)
                self.board_unit_meta.pop(out_cell, None)
                self._rebuild_unit_equipped_items(out_name)
                if hasattr(brain, "remove_shadow_unit"):
                    brain.remove_shadow_unit(out_name)
                self._mark_board_cell_operated(out_cell, "", op_kind="vacate", round_num=rnd_i)

                cur_exp, occ_s2 = _scan_live()
                if occ_s2:
                    cur_occ = occ_s2
                sw_cands = self._build_unit_candidate_cells(
                    brain,
                    in_name,
                    planned_rep,
                    set(self.occupied_board_cells),
                    safe_fallback_cells,
                    preferred_cell=out_cell,
                    prioritize_preferred=True,
                )
                for tc, tr, tf in sw_cands[:2]:
                    actor.deploy_from_bench(in_slot, tc, tr, tf, shop_expanded=cur_exp, unit_name=in_name)
                    cur_exp, occ_after_sw = _scan_live()
                    if bench_locked or (in_slot not in occ_after_sw) or (len(occ_after_sw) < len(cur_occ)):
                        cur_occ = [s for s in occ_after_sw if s != in_slot] if bench_locked else occ_after_sw
                        self.occupied_board_cells.add((tc, tr))
                        self.board_unit_records[(tc, tr)] = in_name
                        bmeta_sw = self._consume_bench_slot(in_slot)
                        self._set_board_unit_meta(
                            (tc, tr),
                            in_name,
                            elite=bmeta_sw.get("elite"),
                            facing=tf,
                            equips=list(bmeta_sw.get("equips") or []),
                            source="verify_repair",
                            confidence=1.0,
                            uncertain=False,
                            inspect_status="none",
                        )
                        self._mark_board_cell_operated((tc, tr), in_name, op_kind="repair_swap", round_num=rnd_i)
                        repairs_done += 1
                        repair_stats["reswapped"] += 1
                        break

        # ── 修复分支 3：上错干员纠错替换（误上弱卡且原预期强卡仍在整备区、同定位分差>=15 且不拆唯一医疗）──
        if repairs_done < max_repairs and (hud_rem is None or hud_rem == 0) and cur_occ:
            for item in corrected_list:
                if repairs_done >= max_repairs:
                    break
                if str(item.get("op_kind") or "") not in ("deploy", "swap"):
                    continue
                cell_w = tuple(item["cell"])
                exp_nm = str(item.get("expected_name") or "").strip()
                act_nm = str(self.board_unit_records.get(cell_w) or item.get("actual_name") or "").strip()
                if not exp_nm or not act_nm or exp_nm == act_nm:
                    continue
                exp_spec = brain.env.catalog.operators.get(exp_nm)
                act_spec = brain.env.catalog.operators.get(act_nm)
                if exp_spec is None or act_spec is None or exp_spec.is_melee != act_spec.is_melee:
                    continue
                healer_cnt = sum(
                    1
                    for nm in self.board_unit_records.values()
                    if (sp := brain.env.catalog.operators.get(nm)) is not None and sp.is_healer
                )
                if act_spec.is_healer and healer_cnt <= 1 and not exp_spec.is_healer:
                    continue
                exp_slot = next(
                    (
                        bs
                        for bs, bn in reversed(self.live_bench_slots)
                        if bn == exp_nm and bs not in repair_skipped_slots and (not cur_occ or bs in cur_occ)
                    ),
                    None,
                )
                if exp_slot is None:
                    continue
                exp_sc = self._unit_deploy_priority(brain, exp_nm, focus_fac, need_healer=(not self._board_has_healer(brain)))
                act_sc = self._unit_deploy_priority(brain, act_nm, focus_fac, need_healer=False)
                if (exp_sc - act_sc) < 15.0:
                    continue

                wc, wr = cell_w
                free_bs = self._pick_free_bench_slot(cur_occ)
                vacated_ok = False
                if free_bs is not None:
                    _safe_print(
                        f"    -> [自修错人纠正] 场上({wc},{wr}) 误上「{act_nm}」(分={act_sc:.1f})，撤回整备#{free_bs} 并换回预期「{exp_nm}」(分={exp_sc:.1f})"
                    )
                    actor.recall_from_board(wc, wr, free_bs, shop_expanded=cur_exp, unit_name=act_nm)
                    cur_exp, occ_rec = _scan_live()
                    new_sl = sorted(set(occ_rec) - set(cur_occ))
                    if new_sl:
                        rec_s = free_bs if free_bs in new_sl else new_sl[0]
                        cur_occ = occ_rec
                        self.live_bench_slots.append((rec_s, act_nm))
                        repair_skipped_slots.add(rec_s)
                        vacated_ok = True
                if not vacated_ok:
                    _safe_print(
                        f"    -> [自修错人纠正] 场上({wc},{wr}) 误上弱卡「{act_nm}」(分={act_sc:.1f})，售出并换回预期「{exp_nm}」(分={exp_sc:.1f})"
                    )
                    actor.sell_board_unit(wc, wr, shop_expanded=cur_exp, unit_name=act_nm)
                    chk_wf = _cap()
                    if chk_wf is not None and getattr(chk_wf, "size", 0) > 0:
                        try:
                            chk_ws = self.vision.read_state(context, chk_wf, read_shop=True, k=ui_scale)
                            if chk_ws.remaining_deploy == 0:
                                _safe_print(f"    [自修·错人纠偏中止] 售出({wc},{wr})后剩余可放仍为 0，取消换回防撞墙")
                                continue
                        except Exception:
                            pass
                    if hasattr(brain, "remove_shadow_unit"):
                        brain.remove_shadow_unit(act_nm)

                self.occupied_board_cells.discard(cell_w)
                self.board_unit_records.pop(cell_w, None)
                self.board_unit_meta.pop(cell_w, None)
                self._rebuild_unit_equipped_items(act_nm)
                self._mark_board_cell_operated(cell_w, "", op_kind="vacate", round_num=rnd_i)

                cur_exp, occ_w2 = _scan_live()
                if occ_w2:
                    cur_occ = occ_w2
                w_cands = self._build_unit_candidate_cells(
                    brain,
                    exp_nm,
                    planned_rep,
                    set(self.occupied_board_cells),
                    safe_fallback_cells,
                    preferred_cell=cell_w,
                    prioritize_preferred=True,
                )
                for tc, tr, tf in w_cands[:2]:
                    actor.deploy_from_bench(exp_slot, tc, tr, tf, shop_expanded=cur_exp, unit_name=exp_nm)
                    cur_exp, occ_w3 = _scan_live()
                    if bench_locked or (exp_slot not in occ_w3) or (len(occ_w3) < len(cur_occ)):
                        cur_occ = [s for s in occ_w3 if s != exp_slot] if bench_locked else occ_w3
                        self.occupied_board_cells.add((tc, tr))
                        self.board_unit_records[(tc, tr)] = exp_nm
                        bmeta_w = self._consume_bench_slot(exp_slot)
                        self._set_board_unit_meta(
                            (tc, tr),
                            exp_nm,
                            elite=bmeta_w.get("elite"),
                            facing=tf,
                            equips=list(bmeta_w.get("equips") or []),
                            source="verify_repair",
                            confidence=1.0,
                            uncertain=False,
                            inspect_status="none",
                        )
                        self._mark_board_cell_operated((tc, tr), exp_nm, op_kind="repair_swap", round_num=rnd_i)
                        repairs_done += 1
                        repair_stats["fixed_wrong"] += 1
                        break

        # ── 修复后闭环复核（只复核本次修复操作过的格位，绝不触发二次修复递归）──
        if repairs_done > 0:
            post_rep_frame = _cap()
            if post_rep_frame is not None and getattr(post_rep_frame, "size", 0) > 0 and self._pending_board_verify:
                rev_st = self._verify_operated_board_cells(
                    context,
                    controller,
                    actor,
                    post_rep_frame,
                    shop_expanded=cur_exp,
                    round_num=rnd_i,
                    brain=brain,
                    remaining_deploy=hud_rem,
                    allow_fallback_last_rem=False,
                )
                repair_stats["reverified"] = int(rev_st.get("checked", 0))
            if self.board_unit_records and hasattr(brain, "reconcile_shadow_board_from_live"):
                brain.reconcile_shadow_board_from_live(self.board_unit_records, self.board_unit_meta)
            _safe_print(
                f"  [实机异常自修完成] R{rnd_i} 共修复 {repairs_done} 项 | "
                f"补部署={repair_stats['redeployed']} 补换人={repair_stats['reswapped']} "
                f"错人纠正={repair_stats['fixed_wrong']} 闭环复核={repair_stats['reverified']}格"
            )
        self._last_board_repair_summary = {"round": rnd_i, **repair_stats}
        return repair_stats, cur_exp, cur_occ

    def _inspect_uncertain_board_cells(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions,
        image: Any,
        *,
        shop_expanded: bool,
        round_num: int = 0,
        brain: OnnxStrongholdBrain | None = None,
        remaining_deploy: int | None = None,
    ) -> int:
        """对场上匿名或标记为不确定的干员格位执行点击详情栏二次确认，补全姓名、精锐状态与已穿装备并安全关闭详情栏。"""
        if actor.dry_run or "board" in self._override_locked_fields:
            return 0
        mc = self.read_manual_control()
        if not mc.get("click_inspect_uncertain", True):
            return 0

        targets: list[tuple[int, int]] = []
        all_cells = sorted(self.occupied_board_cells | set(self.board_unit_records.keys()))
        for cell in all_cells:
            nm = str(self.board_unit_records.get(cell, "") or "")
            meta = self.board_unit_meta.get(cell, {})
            status = str(meta.get("inspect_status") or "")
            needs = (not nm) or bool(meta.get("uncertain", False)) or (status == "uninspected")
            if not needs:
                continue
            sig = (int(round_num), len(all_cells), nm, status)
            if status in ("confirmed", "failed") and self._inspected_board_sig.get(cell) == sig:
                continue
            targets.append(cell)

        if not targets:
            return 0

        inspected_cnt = 0
        for col, row in targets:
            sig = (int(round_num), len(all_cells), str(self.board_unit_records.get((col, row), "") or ""))
            tap_pt = self.geo.board_cell_point(
                col,
                row,
                actor.w,
                actor.h,
                shop_expanded=shop_expanded,
                is_drag_start=False,
            )
            rd = self.inspect_point_via_detail(
                context,
                controller,
                actor,
                tap_pt,
                expected_kind="operator",
                before_image=image,
                shop_expanded=shop_expanded,
                label=f"场上({col},{row})",
            )
            prev_meta = dict(self.board_unit_meta.get((col, row)) or {})
            if rd.name and rd.kind == "operator":
                self.occupied_board_cells.add((col, row))
                self.board_unit_records[(col, row)] = rd.name
                elite_val = bool(rd.elite == 1) if rd.elite is not None else prev_meta.get("elite")
                eq_list = list(rd.equips) if rd.equips else list(prev_meta.get("equips") or [])
                self._set_board_unit_meta(
                    (col, row),
                    rd.name,
                    elite=elite_val,
                    facing=str(prev_meta.get("facing") or "right"),
                    equips=eq_list,
                    source="detail_panel",
                    confidence=float(rd.confidence),
                    uncertain=False,
                    inspect_status="confirmed",
                )
                self._rebuild_unit_equipped_items(rd.name)
                if brain is not None and "board" not in getattr(brain, "_override_locked_fields", ()):
                    for u in brain.env.board:
                        if u.spec.name == rd.name:
                            if rd.elite is not None:
                                u.elite = bool(rd.elite == 1)
                            break
                self._board_empty_fail_rounds.pop((col, row), None)
                self._inspected_board_sig[(col, row)] = (sig[0], sig[1], rd.name, "confirmed")
                inspected_cnt += 1
            else:
                fail_rounds = self._board_empty_fail_rounds.setdefault((col, row), set())
                fail_rounds.add(int(round_num))
                eff_rem = remaining_deploy
                if eff_rem is None and self._last_live_state is not None:
                    eff_rem = getattr(self._last_live_state, "remaining_deploy", None)
                cur_board_cnt = len(self.occupied_board_cells | set(self.board_unit_records.keys()))
                overcount = False
                if eff_rem is not None and brain is not None:
                    deploy_cap = int(getattr(getattr(brain, "env", None), "deploy_cap", 0) or 0)
                    if deploy_cap > 0:
                        hud_deployed = max(0, deploy_cap - max(0, int(eff_rem)))
                        overcount = cur_board_cnt > hud_deployed
                if (not rd.name) and (overcount or len(fail_rounds) >= 2):
                    ghost_nm = str(self.board_unit_records.pop((col, row), "") or prev_meta.get("name", ""))
                    self.occupied_board_cells.discard((col, row))
                    self.board_unit_meta.pop((col, row), None)
                    self._inspected_board_sig.pop((col, row), None)
                    self._board_empty_fail_rounds.pop((col, row), None)
                    if ghost_nm:
                        self._rebuild_unit_equipped_items(ghost_nm)
                    reason = "人口超记" if overcount else f"连续 {len(fail_rounds)} 回合空点"
                    _safe_print(
                        f"  [清理虚空干员] 场上({col},{row})({ghost_nm or '匿名'}) 确认空位（{reason}），已移除幽灵记录"
                    )
                else:
                    self._set_board_unit_meta(
                        (col, row),
                        str(self.board_unit_records.get((col, row), prev_meta.get("name", "")) or ""),
                        elite=prev_meta.get("elite"),
                        facing=str(prev_meta.get("facing") or ""),
                        equips=list(prev_meta.get("equips") or []),
                        source=str(prev_meta.get("source") or "occupied"),
                        confidence=float(rd.confidence),
                        uncertain=True,
                        inspect_status="failed",
                    )
                    self._inspected_board_sig[(col, row)] = (sig[0], sig[1], sig[2], "failed")
        return inspected_cnt

    def _save_ai_memory_snapshot(
        self,
        *,
        phase: str | None = None,
        ui_scale: float = 1.0,
        min_interval: float = 0.0,
    ) -> bool:
        """节流 + 原子落盘 AI 识别与记忆快照到 ai_memory_state.json，供前端实时读取。"""
        now = time.monotonic()
        if phase:
            self._last_phase_tag = phase
        if min_interval > 0.0 and (now - self._last_state_dump_ts) < min_interval:
            return False
        tmp_path: Path | None = None
        try:
            payload = self.build_ai_memory_snapshot(phase=phase, ui_scale=ui_scale)
            preset_snap = self._build_preset_snapshot_info(self._active_brain)
            if preset_snap is not None:
                payload["preset"] = preset_snap
            raw = json.dumps(payload, ensure_ascii=False)
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_path.with_name(
                f"{self._state_path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.json"
            )
            tmp_path.write_text(raw, encoding="utf-8")
            for attempt in range(2):
                try:
                    os.replace(str(tmp_path), str(self._state_path))
                    self._last_state_dump_ts = now
                    return True
                except PermissionError:
                    if attempt == 0:
                        time.sleep(0.015)
            return False
        except Exception:
            return False
        finally:
            if tmp_path is not None and tmp_path.is_file():
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _check_auto_input(self, setting: str | None = None) -> None:
        mc = self.read_manual_control()
        if mc["paused"]:
            raise _AutoInputStopped("人工接管，停止自动触控")
        if setting and not mc[setting]:
            raise _AutoInputStopped(f"自动操作已关闭：{setting}")

    def read_manual_control(self) -> dict[str, Any]:
        """读取前端控制台写入的实时热控制配置（人工暂停接管 / 摆完暂停纠正 / 自动穿装 / 详情查名 / 装备优先主力 / 热指令队列）。"""
        state = {
            **self.DEFAULT_MANUAL_CONTROL,
            "equip_priority_ops": [],
            "pending_commands": [],
        }
        try:
            if self._control_path.is_file():
                raw = json.loads(self._control_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    state["paused"] = bool(raw.get("paused", False))
                    state["pause_before_ready"] = bool(raw.get("pause_before_ready", False))
                    state["auto_equip"] = bool(raw.get("auto_equip", True))
                    state["auto_pick_reward"] = bool(raw.get("auto_pick_reward", True))
                    state["auto_pick_strategy"] = bool(raw.get("auto_pick_strategy", True))
                    state["click_inspect_uncertain"] = bool(raw.get("click_inspect_uncertain", True))
                    pri = raw.get("equip_priority_ops")
                    if isinstance(pri, list):
                        state["equip_priority_ops"] = [str(x).strip() for x in pri if str(x).strip()]
                    cmds = raw.get("pending_commands")
                    if isinstance(cmds, list):
                        state["pending_commands"] = [c for c in cmds if isinstance(c, dict)]
                else:
                    state["paused"] = True
        except (OSError, ValueError):
            state["paused"] = True
        return state

    def read_active_preset(self) -> dict[str, Any] | None:
        """热读取当前启用的自定义预设阵容（按 mtime_ns 缓存，零多余磁盘开销，未启用返回 None）。"""
        if self._preset_reader.path != self._preset_path:
            self._preset_reader = PresetStoreReader(self._preset_path)
        return self._preset_reader.get_active_preset()

    def _build_preset_snapshot_info(self, brain: OnnxStrongholdBrain | None) -> dict[str, Any] | None:
        preset = self.read_active_preset()
        if not preset:
            return None
        p_units = list(preset.get("units") or ())
        res_ops = list(preset.get("reserve_ops") or ())
        board_names = list(self.board_unit_records.values())
        bench_names = [bn for _s, bn in self.live_bench_slots if bn]
        if brain is not None:
            if not board_names and brain.env.board:
                board_names = [u.spec.name for u in brain.env.board]
            if not bench_names and brain.env.bench:
                bench_names = [u.spec.name for u in brain.env.bench]
        rem_owned: dict[str, int] = {}
        for nm in board_names + bench_names:
            rem_owned[nm] = rem_owned.get(nm, 0) + 1
        rem_board: dict[str, int] = {}
        for nm in board_names:
            rem_board[nm] = rem_board.get(nm, 0) + 1
        owned_cnt = 0
        placed_cnt = 0
        exact_cnt = 0
        missing: list[str] = []
        for u in p_units:
            nm = str(u.get("name") or "")
            c_xy = (int(u.get("col", 0)), int(u.get("row", 0)))
            if self.board_unit_records.get(c_xy) == nm:
                exact_cnt += 1
            if rem_board.get(nm, 0) > 0:
                rem_board[nm] -= 1
                placed_cnt += 1
            if rem_owned.get(nm, 0) > 0:
                rem_owned[nm] -= 1
                owned_cnt += 1
            else:
                missing.append(nm)
        return {
            "enabled": True,
            "id": str(preset.get("id") or ""),
            "name": str(preset.get("name") or ""),
            "mode": str(preset.get("mode") or "assist"),
            "map_id": str(preset.get("map_id") or ""),
            "lock_positions": bool(preset.get("lock_positions", True)),
            "total": len(p_units),
            "owned": owned_cnt,
            "placed": placed_cnt,
            "exact": exact_cnt,
            "missing": missing,
            "units": p_units,
            "reserve_ops": res_ops,
        }

    def inspect_point_via_detail(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions,
        tap_pt: Any,
        *,
        expected_kind: str | None = None,
        before_image: Any = None,
        shop_expanded: bool | None = None,
        label: str = "",
    ) -> DetailPanelReading:
        """
        识别不确定时，单击目标角色/装备弹出详情栏 → 差分定位并 OCR 读取精准官方名称与装备职能 → 点空白关闭详情栏！
        单次点击绝不触发商店购买（商店需点「确认购买」才扣费），点空白立即收起详情栏零副作用。
        """
        before = before_image if before_image is not None else controller.post_screencap().wait().get()
        actor.click(tap_pt, f"点击查详情:{label or '未知目标'}")
        reading = DetailPanelReading(name=None, kind=None, confidence=0.0)
        try:
            actor._sleep(240)
            after = controller.post_screencap().wait().get()
            self._save_live_preview(after, min_interval=0.0)
            reading = self.vision.read_detail_panel(
                context,
                after,
                before_image=before,
                expected_kind=expected_kind,
            )
        except Exception as exc:
            _safe_print(f"  [详情查名异常] {label or '目标'} 解析失败，已安全关闭详情栏并降级: {exc}")
            reading = DetailPanelReading(name=None, kind=None, confidence=0.0)
        finally:
            eff_expanded = (
                bool(shop_expanded)
                if shop_expanded is not None
                else bool(getattr(self._last_live_state, "shop_expanded", False))
            )
            try:
                if hasattr(actor, "dismiss_detail_safe"):
                    actor.dismiss_detail_safe(self.occupied_board_cells, self.geo, shop_expanded=eff_expanded)
                else:
                    actor.dismiss_detail()
                actor._sleep(100)
                # 若关闭后真实画面仍残留左侧详情蓝血条（如点击落在了边缘/被动画吞掉），改用顶部安全空白补关一次！
                if controller is not None and not getattr(actor, "dry_run", False):
                    chk_dis = controller.post_screencap().wait().get()
                    if (
                        chk_dis is not None
                        and getattr(chk_dis, "size", 0) > 0
                        and (int(chk_dis.max()) - int(chk_dis.min())) >= 8
                        and self.vision.has_detail_panel(chk_dis)
                    ):
                        actor.dismiss_detail()
                        actor._sleep(120)
            except Exception as dismiss_exc:
                _safe_print(f"  [详情关闭异常] {label or '目标'} 关闭详情栏失败: {dismiss_exc}")
        role_cn = {"special": "消耗神器", "tank": "坦装", "dps": "输出装", "any": "通用"}.get(reading.equip_role, "通用")
        if reading.name:
            _safe_print(
                f"  [详情查名] {label or '目标'} -> 「{reading.name}」({reading.kind or '?'}"
                + (f" · {role_cn}" if reading.kind == "equipment" else "")
                + f", 置信度={reading.confidence:.2f})"
            )
        else:
            _safe_print(f"  [详情查名] {label or '目标'} 未从详情栏解析出官方名（职能倾向={role_cn}）")
        return reading

    def _write_manual_control(self, state: dict[str, Any]) -> None:
        write_control(self._control_path, state)

    def pop_manual_commands(self) -> list[dict[str, Any]]:
        """原子取出并清空待执行的手动纠正热指令队列，确保每条指令只执行一次。"""
        try:
            with control_lock(self._control_path):
                st = self.read_manual_control()
                cmds = list(st.get("pending_commands") or [])
                if cmds:
                    st["pending_commands"] = []
                    # 仅恢复取出确认指令时的暂停，保留稍后到达的人工接管。
                    if any(c.get("cmd") == "click_ready" for c in cmds):
                        st["paused"] = False
                    self._write_manual_control(st)
                return cmds
        except OSError as exc:
            _safe_print(f"[手动指令] 队列提交失败，本次不执行：{exc}")
            return []

    def check_manual_control(self, image: Any) -> tuple[bool, dict[str, Any]]:
        """供主循环高频检测：若当前处于人工接管暂停态或存在待执行热指令，立刻接管并阻断自动买牌/选奖。"""
        self._save_live_preview(image, min_interval=1.0)
        mc = self.read_manual_control()
        if mc["paused"] or mc["pending_commands"]:
            return True, {"paused": mc["paused"], "pending": len(mc["pending_commands"])}
        return False, {}

    def resolve_transform_covenant(self, brain: OnnxStrongholdBrain, equip_name: str | None) -> str | None:
        """查询装备在搭配『变形同构体』时可赋予穿戴者的额外盟约（单独佩戴无转职效果）。"""
        if not equip_name:
            return None
        nm = str(equip_name).strip()
        if nm in TRANSFORM_EQUIP_TO_COVENANT:
            return TRANSFORM_EQUIP_TO_COVENANT[nm]
        job_map = getattr(brain.env.catalog, "job_change_equip_map", None)
        if isinstance(job_map, dict) and nm in job_map:
            return str(job_map[nm])
        return None

    @staticmethod
    def _equip_inst_name(eq_obj: Any) -> str:
        """安全提取 EquipInst（eq.spec.name）或 EquipmentSpec（eq.name）的装备名称。"""
        if eq_obj is None:
            return ""
        spec = getattr(eq_obj, "spec", None)
        if spec is not None:
            nm = getattr(spec, "name", "")
            if nm:
                return str(nm)
        nm = getattr(eq_obj, "name", "")
        return str(nm) if nm else ""

    def _rebuild_unit_equipped_items(self, unit_name: str | None = None) -> None:
        """按当前在场 board_unit_meta 格级权威装备重新聚合刷新 unit_equipped_items，防止售出/撤回同名干员后装备串台。"""
        if unit_name is not None:
            names = [str(unit_name)]
        else:
            self.unit_equipped_items.clear()
            names = sorted({str(nm) for nm in self.board_unit_records.values() if nm})
        for nm in names:
            agg: list[str] = []
            for cell, cell_nm in sorted(self.board_unit_records.items()):
                if cell_nm != nm:
                    continue
                meta = self.board_unit_meta.get(cell) or {}
                for eq_nm in meta.get("equips") or ():
                    eq_s = str(eq_nm).strip()
                    if eq_s and eq_s not in agg:
                        agg.append(eq_s)
            if agg:
                self.unit_equipped_items[nm] = agg[:2]
            else:
                self.unit_equipped_items.pop(nm, None)

    def _record_unit_equipped(self, unit_name: str, equip_name: str | None) -> None:
        """记录实机某名在场干员已穿上的装备名称，用于判断『变形同构体 + 搭档装备』双件转职闭环。"""
        if not unit_name or not equip_name:
            return
        eq_nm = str(equip_name).strip()
        if not eq_nm or eq_nm.startswith("装备#"):
            return
        self.unit_equipped_items.setdefault(unit_name, []).append(eq_nm)

    def _record_cell_equipped(
        self,
        cell: tuple[int, int] | None,
        unit_name: str,
        equip_name: str | None,
        *,
        elite: bool = False,
    ) -> None:
        """同时同步棋盘格级元数据与干员名级穿装账本。"""
        if not unit_name or not equip_name:
            return
        eq_nm = str(equip_name).strip()
        if not eq_nm or eq_nm.startswith("装备#"):
            return
        self._record_unit_equipped(unit_name, eq_nm)
        if cell is not None:
            meta = self.board_unit_meta.get(cell) or {}
            cur_eqs = list(meta.get("equips") or [])
            cur_items = [
                {"name": str(it.get("name") or "").strip(), "elite": bool(it.get("elite", False))}
                for it in (meta.get("equip_items") or [])
                if isinstance(it, dict) and str(it.get("name") or "").strip()
            ]
            if len(cur_items) != len(cur_eqs):
                cur_items = [{"name": str(nm), "elite": False} for nm in cur_eqs]
            if len(cur_eqs) < 2:
                cur_eqs.append(eq_nm)
                cur_items.append({"name": eq_nm, "elite": bool(elite)})
            self._set_board_unit_meta(cell, unit_name, equips=cur_eqs, equip_items=cur_items)

    def _pick_locked_equip_slot(
        self,
        brain: OnnxStrongholdBrain,
        occ_eq: list[int],
        *,
        to_tank: bool,
    ) -> int:
        """在 equip_bag 被覆盖锁定时，按 env._equip_from_bag 同向规则选择最匹配的装备槽位。"""
        catalog = brain.env.catalog
        focus_fac = getattr(brain, "focus_faction", None) or getattr(brain.env, "focus_faction", None)
        has_damaztic_carrier = any(
            any(self._equip_inst_name(e) == ISOMORPH_EQUIP_NAME for e in u.equips)
            for u in brain.env.board
            if len(u.equips) < 2
        ) or any(
            ISOMORPH_EQUIP_NAME in (m.get("equips") or ()) and len(m.get("equips") or ()) < 2
            for m in self.board_unit_meta.values()
        )
        if has_damaztic_carrier and focus_fac:
            board_cov_now = brain.env._covenant_counts(brain.env.board)
            if board_cov_now.get(focus_fac, 0) < 6:
                emblem_slots: list[tuple[int, int]] = []
                for s_e in occ_eq:
                    rd_e = self._inspected_equip_cache.get(s_e)
                    nm_e = str(rd_e.name or "") if rd_e is not None else ""
                    if nm_e and self.resolve_transform_covenant(brain, nm_e) == focus_fac:
                        el_e = 1 if (rd_e is not None and rd_e.elite == 1) else 0
                        emblem_slots.append((el_e, -int(s_e)))
                if emblem_slots:
                    _, neg_s = max(emblem_slots)
                    return -neg_s

        def _score_key(slot_i: int) -> tuple[float, int, int]:
            rd_i = self._inspected_equip_cache.get(slot_i)
            nm_i = str(rd_i.name or "") if rd_i is not None else ""
            el_i = bool(rd_i is not None and rd_i.elite == 1)
            role_i = str(rd_i.equip_role or "any") if rd_i is not None else "any"
            spec_i = catalog.equipments.get(nm_i) if nm_i else None
            if to_tank:
                sc_i = float(spec_i.defensive_score(el_i)) if spec_i is not None else -1.0
                role_pref = 2 if role_i == "tank" else (1 if role_i == "any" else 0)
            else:
                sc_i = float(spec_i.offensive_score(el_i)) if spec_i is not None else -1.0
                role_pref = 2 if role_i == "dps" else (1 if role_i == "any" else 0)
            return (sc_i, role_pref, -int(slot_i))

        return max(occ_eq, key=_score_key)

    def _refresh_shadow_last_placement(self, brain: OnnxStrongholdBrain) -> None:
        """按当前控制器棋盘站位与 brain.env.board 重建 last_placement，保持穿装后观测与属性同步。"""
        from combat_sim import FACINGS, PlacedUnit, TacticalPlacer, compute_attack_cells

        if not brain.env.board:
            brain.env.last_placement = TacticalPlacer.summarize_placements(brain.env.map_data, [])
            return
        pool = list(brain.env.board)
        placed_units: list[PlacedUnit] = []
        for cell, nm in sorted(self.board_unit_records.items()):
            col, row = int(cell[0]), int(cell[1])
            tile = brain.env.map_data.tiles.get((col, row))
            if tile is None:
                continue
            meta = self.board_unit_meta.get(cell) or {}
            m_elite = meta.get("elite")
            m_equips = list(meta.get("equips") or [])
            cands = [(idx, u) for idx, u in enumerate(pool) if u.spec.name == nm]
            if not cands:
                continue
            _, u_match = max(
                cands,
                key=lambda item: (
                    1 if (m_elite is not None and bool(item[1].elite) == bool(m_elite)) else 0,
                    1 if [self._equip_inst_name(e) for e in item[1].equips] == m_equips else 0,
                ),
            )
            pool.remove(u_match)
            facing = str(meta.get("facing") or "right").strip().lower()
            if facing not in FACINGS:
                facing = "right"
            cs = u_match.to_combat_spec()
            atk_cells = compute_attack_cells(col, row, cs.range_offsets, facing)
            sk_atk_cells = (
                compute_attack_cells(col, row, cs.skill_range_offsets, facing)
                if cs.skill_range_offsets
                else frozenset()
            )
            placed_units.append(
                PlacedUnit(
                    unit=cs,
                    col=col,
                    row=row,
                    facing=facing,
                    is_high=tile.is_high,
                    attack_cells=atk_cells,
                    is_sealed_ground=tile.is_sealed_ground,
                    special_terrain=tile.special_terrain,
                    skill_attack_cells=sk_atk_cells,
                )
            )
        if placed_units:
            brain.env.last_placement = TacticalPlacer.summarize_placements(brain.env.map_data, placed_units)

    def _sync_shadow_equip_to_board(
        self,
        brain: OnnxStrongholdBrain | None,
        *,
        equip_name: str | None,
        equip_elite: bool = False,
        target_name: str,
        target_elite: bool | None = None,
        prev_equip_count: int | None = None,
        force_skip_shadow: bool = False,
    ) -> bool:
        """
        将实机已穿出的装备精确同步到 brain.env.equip_bag 与 brain.env.board 对应干员，
        避免调用 brain.apply_shadow_action(ACT_EQUIP_*) 触发 env._equip_from_bag 另挑他物/他人导致双端失步。
        """
        if brain is None:
            return False
        eq_clean = str(equip_name or "").strip()
        if not eq_clean or eq_clean.startswith("装备#"):
            return force_skip_shadow

        popped_eq: Any = None
        bag = getattr(brain.env, "equip_bag", None)
        if bag:
            eq_matches = [
                (idx, eq_inst)
                for idx, eq_inst in enumerate(bag)
                if self._equip_inst_name(eq_inst) == eq_clean
            ]
            if eq_matches:
                best_idx, _ = max(
                    eq_matches,
                    key=lambda item: (1 if bool(getattr(item[1], "elite", False)) == bool(equip_elite) else 0, -item[0]),
                )
                popped_eq = bag.pop(best_idx)

        if popped_eq is None and not force_skip_shadow:
            return False

        if popped_eq is None:
            from env import EquipInst

            eq_spec = brain.env.catalog.equipments.get(eq_clean)
            if eq_spec is not None:
                popped_eq = EquipInst(spec=eq_spec, elite=bool(equip_elite))

        if popped_eq is not None:
            board_cands = [
                u for u in getattr(brain.env, "board", [])
                if u.spec.name == target_name and len(u.equips) < 2
            ]
            if board_cands:
                target_u = max(
                    board_cands,
                    key=lambda u: (
                        1 if (target_elite is not None and bool(u.elite) == bool(target_elite)) else 0,
                        1 if (prev_equip_count is not None and len(u.equips) == prev_equip_count) else 0,
                    ),
                )
                target_u.equips.append(popped_eq)
        self._refresh_shadow_last_placement(brain)
        if hasattr(brain.env, "steps_this_round"):
            brain.env.steps_this_round = min(37, int(brain.env.steps_this_round) + 1)
        return True

    def _unit_worn_items(self, brain: OnnxStrongholdBrain, unit_name: str) -> list[str]:
        """合并实机穿装账本、棋盘格级元数据与影子阵容装备记录，返回该干员当前已佩戴的装备列表。"""
        items: list[str] = list(self.unit_equipped_items.get(unit_name, []))
        for meta in self.board_unit_meta.values():
            if meta.get("name") == unit_name:
                for eq_nm in meta.get("equips") or ():
                    if eq_nm and eq_nm not in items:
                        items.append(str(eq_nm))
        for u in brain.env.board:
            if u.spec.name == unit_name:
                for eq in u.equips:
                    eq_nm = self._equip_inst_name(eq)
                    if eq_nm and eq_nm not in items:
                        items.append(eq_nm)
        return items

    def _unit_covenant_status(
        self,
        brain: OnnxStrongholdBrain,
        unit_name: str,
        covenant: str,
    ) -> tuple[bool, bool]:
        """检查干员是否已拥有目标盟约（原生词条，或同时佩戴『变形同构体 + 对应搭档装备』），以及是否带『调和』。"""
        spec = brain.env.catalog.operators.get(unit_name)
        native_has = bool(spec is not None and covenant in spec.all_covenants)
        worn = self._unit_worn_items(brain, unit_name)
        isomorph_granted = False
        if ISOMORPH_EQUIP_NAME in worn:
            isomorph_granted = any(
                other_eq != ISOMORPH_EQUIP_NAME and self.resolve_transform_covenant(brain, other_eq) == covenant
                for other_eq in worn
            )
        has_harmony = bool(
            spec is not None
            and "调和" in spec.all_covenants
            and covenant in brain.env.catalog.core_covenants
        )
        return (native_has or isomorph_granted), has_harmony

    def _select_equip_targets(
        self,
        brain: OnnxStrongholdBrain,
        focus_faction: str | None,
        *,
        prefer_tank: bool = False,
        priority_ops: list[str] | None = None,
        exclude_cells: set[tuple[int, int]] | None = None,
        equip_name: str | None = None,
        pending_equip_names: tuple[str, ...] = (),
    ) -> list[tuple[tuple[int, int], str]]:
        """
        排序装备穿戴目标列表：
          - 6 阶『变形同构体』或场上/待穿区同时存在『变形同构体』时：启用搭档转职智能，优先让尚未拥有目标盟约的高阶主力输出干员凑齐『变形同构体 + 搭档装备』获得 +1 盟约人口；
          - 普通无『变形同构体』场景：『谢拉格不融冰』等装备单独佩戴无转职效果，绝不排斥谢拉格本家核心，直接优先穿给高频/范围/技能型主C（含灵知/银灰/初雪/锏/耶拉等驾驶员）挂寒冷冻人叠层！
        """
        excl = exclude_cells or set()
        records = [(cell, nm) for cell, nm in self.board_unit_records.items() if cell not in excl]
        if not records:
            return []
        pri_list = [p.strip() for p in (priority_ops or []) if p.strip()]
        eq_clean = str(equip_name or "").strip()
        transform_cov = self.resolve_transform_covenant(brain, eq_clean)

        def _pri_rank_for(nm: str) -> int:
            for idx_p, pname in enumerate(pri_list):
                if pname == nm or (len(pname) >= 2 and pname in nm):
                    return len(pri_list) - idx_p
            return 0

        def _carry_profile(nm: str) -> tuple[int, float]:
            spec = brain.env.catalog.operators.get(nm)
            if spec is None:
                return (-1, 0.0)
            dps_role = 0 if spec.is_healer else (1 if spec.profession == "重装" else 2)
            on_shadow_board = [u for u in brain.env.board if u.spec.name == nm]
            elite_bonus = 24.0 if any(u.elite for u in on_shadow_board) else 0.0
            score = (
                float(spec.tier) * 15.0
                + float(spec.normal_power) * 0.20
                + elite_bonus
                + (8.0 if on_shadow_board else 0.0)
            )
            return (dps_role, score)

        # 1) 正在穿戴『变形同构体』本身：优先配给已携带搭档装备且缺少该盟约的非本家主C，或预留空位准备与待穿搭档装备合体
        if eq_clean == ISOMORPH_EQUIP_NAME:
            bag_partner_covs = [
                c for p_nm in pending_equip_names
                if p_nm != ISOMORPH_EQUIP_NAME and (c := self.resolve_transform_covenant(brain, p_nm)) is not None
            ]

            def _isomorph_key(item: tuple[tuple[int, int], str]) -> tuple[int, int, int, int, float]:
                _cell, nm = item
                dps_role, carry_sc = _carry_profile(nm)
                if dps_role < 0:
                    return (-1, 0, 0, 0, 0.0)
                worn = self._unit_worn_items(brain, nm)
                if ISOMORPH_EQUIP_NAME in worn or len(worn) >= 2:
                    iso_stage = 0
                else:
                    iso_stage = 1
                    for w_eq in worn:
                        w_cov = self.resolve_transform_covenant(brain, w_eq)
                        if w_cov is not None:
                            already_has, has_harm = self._unit_covenant_status(brain, nm, w_cov)
                            if not already_has:
                                iso_stage = max(
                                    iso_stage,
                                    (5 if (focus_faction and w_cov == focus_faction) else 4) - (1 if has_harm else 0),
                                )
                    if iso_stage == 1 and not worn and bag_partner_covs:
                        for b_cov in bag_partner_covs:
                            already_has, has_harm = self._unit_covenant_status(brain, nm, b_cov)
                            if not already_has:
                                iso_stage = max(
                                    iso_stage,
                                    (3 if (focus_faction and b_cov == focus_faction) else 2) - (1 if has_harm else 0),
                                )
                    elif iso_stage == 1 and focus_faction:
                        already_f, _ = self._unit_covenant_status(brain, nm, focus_faction)
                        if not already_f:
                            iso_stage = 2
                pri_r = _pri_rank_for(nm)
                return (iso_stage, 1 if pri_r > 0 else 0, pri_r, dps_role, carry_sc)

            records.sort(key=_isomorph_key, reverse=True)
            return records

        # 2) 穿戴 24 件搭档装备：仅当场上有未满装干员佩戴『变形同构体』或待穿区同时有『变形同构体』时，才启用非本家转职配对逻辑！
        board_has_open_isomorph = any(
            ISOMORPH_EQUIP_NAME in (w_b := self._unit_worn_items(brain, nm))
            and len(w_b) < 2
            and not self._unit_covenant_status(brain, nm, transform_cov)[0]
            for _c, nm in records
        )
        bag_has_isomorph = ISOMORPH_EQUIP_NAME in pending_equip_names
        if transform_cov is not None and (board_has_open_isomorph or bag_has_isomorph):
            def _paired_transform_key(item: tuple[tuple[int, int], str]) -> tuple[int, int, int, int, float]:
                _cell, nm = item
                dps_role, carry_sc = _carry_profile(nm)
                if dps_role < 0:
                    return (-1, 0, 0, 0, 0.0)
                worn = self._unit_worn_items(brain, nm)
                already_has, has_harmony = self._unit_covenant_status(brain, nm, transform_cov)
                pair_rank = 0
                if not already_has:
                    if ISOMORPH_EQUIP_NAME in worn and len(worn) < 2:
                        # 场上该干员已佩戴变形同构体且尚缺该盟约 -> 穿上立即激活 +1 盟约人口！
                        pair_rank = 3 if not has_harmony else 2
                    elif (not board_has_open_isomorph) and bag_has_isomorph and len(worn) == 0:
                        # 待穿区同时躺着变形同构体 -> 先把搭档装备穿给空槽非本家主C，紧接着变形同构体自动落同人合体！
                        pair_rank = 2 if not has_harmony else 1
                pri_r = _pri_rank_for(nm)
                if pair_rank > 0:
                    return (pair_rank, 1 if pri_r > 0 else 0, pri_r, dps_role, carry_sc)
                # 无法触发同构体转职时退回常规主C评分，不排斥本家核心
                base_sc = self._unit_deploy_priority(brain, nm, focus_faction)
                return (0, 1 if pri_r > 0 else 0, pri_r, dps_role, base_sc)

            records.sort(key=_paired_transform_key, reverse=True)
            return records

        # 3) 常规穿装（无变形同构体）：『谢拉格不融冰』优先穿给高频/范围/技能型主C（含灵知/银灰/初雪/锏/耶拉等本家核心）挂寒冷叠冻结！
        def _sort_key(item: tuple[tuple[int, int], str]) -> tuple[int, int, int, float]:
            _cell, nm = item
            pri_rank = _pri_rank_for(nm)
            spec = brain.env.catalog.operators.get(nm)
            role_bonus = 0
            extra_driver = 0.0
            if spec is not None:
                if eq_clean == "谢拉格不融冰":
                    if spec.is_healer:
                        role_bonus = 0
                    elif spec.profession == "重装":
                        role_bonus = 1
                    elif nm in KJERAG_ICE_DRIVER_OPS or spec.profession in ("狙击", "术师", "辅助"):
                        role_bonus = 3
                    else:
                        role_bonus = 2
                    if nm in KJERAG_ICE_DRIVER_OPS:
                        extra_driver = 16.0
                elif eq_clean == "萨尔贡浓茶":
                    role_bonus = 0 if spec.is_healer else (3 if "萨尔贡" in spec.core_covenants else 2)
                    if "萨尔贡" in spec.core_covenants and not spec.is_healer:
                        extra_driver = 14.0
                elif eq_clean == "莱塔尼亚小鼓":
                    # 无变形同构体时无转职效果：优先穿给莱塔尼亚群攻/技能核心（任意击倒/小节/乐部消逝即回 2/4 技力）
                    is_leith_core = "莱塔尼亚" in spec.core_covenants
                    role_bonus = 3 if (is_leith_core and (not spec.is_healer or nm == "纯烬艾雅法拉")) else (2 if not spec.is_healer else 0)
                    if is_leith_core:
                        extra_driver = 16.0 if nm in ("艾雅法拉", "纯烬艾雅法拉", "黑键", "车尔尼") else 12.0
                elif eq_clean == "卡西米尔竞技旗":
                    # 无变形同构体时无转职效果：优先穿给卡西米尔主力爆发输出（部署后 15s 135%/160% 增伤）
                    is_kazi_core = "卡西米尔" in spec.core_covenants
                    role_bonus = 0 if spec.is_healer else (3 if is_kazi_core else 2)
                    if is_kazi_core and not spec.is_healer:
                        extra_driver = 16.0 if nm in ("玛恩纳", "耀骑士临光", "远牙", "薇薇安娜", "焰尾") else 12.0
                elif prefer_tank:
                    is_def = spec.is_melee and (spec.profession == "重装" or spec.n_block >= 3)
                    role_bonus = 3 if is_def else (2 if spec.is_melee else (0 if spec.is_healer else 1))
                else:
                    role_bonus = 2 if not spec.is_healer else 0
            base_score = self._unit_deploy_priority(brain, nm, focus_faction) + extra_driver
            return (1 if pri_rank > 0 else 0, pri_rank, role_bonus, base_score)

        records.sort(key=_sort_key, reverse=True)
        return records

    def _auto_equip_remaining(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions,
        brain: OnnxStrongholdBrain,
        *,
        model_path: str,
        shop_expanded: bool,
        ui_scale: float = 1.0,
        dry_run: bool = False,
        max_equips: int = 5,
        force: bool = False,
    ) -> int:
        """
        Phase C 智能自动穿装备闭环：
          - 视觉现扫第 4 行 5 格装备区，按从右往左（4 -> 0）逐件穿给场上真实主力；
          - 严格优先服从主人在控制台指定的「装备优先干员」，其次按战力/专精/近远程排序；
          - 每件装备拖拽后重新现扫确认该槽消失；若未消失（目标干员已满 2 件或被手挪），标记满装并自动顺延下一名主力！
        """
        mc = self.read_manual_control()
        if not force and not mc["auto_equip"]:
            return 0
        if dry_run:
            return 0

        locked_eq = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
        equip_locked = "equip_bag" in locked_eq

        frame = controller.post_screencap().wait().get()
        # 自动穿装前先清场：若画面仍残留干员详情栏或白色攻击范围/选朝向大菱形遮罩，先关掉再扫装备，严防把场上干员误扫为装备！
        if frame is not None and getattr(frame, "size", 0) > 0:
            for _clr_i in range(2):
                if not self.vision.is_sell_overlay_visible(context, frame):
                    break
                if _clr_i == 0 and hasattr(actor, "dismiss_detail_safe"):
                    actor.dismiss_detail_safe(self.occupied_board_cells, self.geo, shop_expanded=bool(shop_expanded))
                else:
                    actor.dismiss_detail()
                actor._sleep(180)
                frame = controller.post_screencap().wait().get()
            if self.vision.is_sell_overlay_visible(context, frame):
                _safe_print("  [自动穿装跳过] 画面仍残留干员详情/选朝向遮罩，跳过本轮穿装以防误点场上干员")
                return 0
        self._save_live_preview(frame, min_interval=0.0)
        cur_expanded = self.vision.is_shop_expanded(context, frame, ui_scale) if context is not None else shop_expanded
        if equip_locked:
            cur_eq = self._locked_equip_slots()
        else:
            cur_eq = self._scan_equip_slots_safe(
                frame,
                shop_expanded=cur_expanded,
                k=ui_scale,
                occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
            )
        self._last_detected_equip_occ = list(cur_eq)
        if not cur_eq:
            self._save_ai_memory_snapshot(phase="自动穿装", ui_scale=ui_scale, min_interval=0.0)
            return 0

        focus_fac = self._infer_model_focus_faction(model_path)
        pri_ops = mc.get("equip_priority_ops") or []
        if not self.board_unit_records:
            _safe_print(
                f"  [自动穿装提示] 装备区检测到 {len(cur_eq)} 件装备 {cur_eq}，但场上站位记录为空（可能为中途重启接管），"
                "请使用控制台「👆 点图穿装」或在模拟器手穿。"
            )
            return 0

        equipped_cnt = 0
        full_cells: set[tuple[int, int]] = {
            c for c, m in self.board_unit_meta.items() if len(m.get("equips") or ()) >= 2
        }
        tried_slots: set[int] = set()
        allow_inspect = bool(mc.get("click_inspect_uncertain", True))

        for _ in range(max_equips):
            if not force and not self.read_manual_control()["auto_equip"]:
                break
            candidates_eq = [s for s in cur_eq if s not in tried_slots]
            if not candidates_eq:
                break
            eq_slot = candidates_eq[0]
            tried_slots.add(eq_slot)

            # 未知装备先点击查看详情栏获取精确名称与职能（消耗神器 / 坦装 / 输出装），避免乱配装！
            eq_info = self._inspected_equip_cache.get(eq_slot)
            if eq_info is None and allow_inspect:
                eq_pt = self.geo.equip_slot_point(eq_slot, actor.w, actor.h, shop_expanded=cur_expanded)
                eq_info = self.inspect_point_via_detail(
                    context,
                    controller,
                    actor,
                    eq_pt,
                    expected_kind="equipment",
                    before_image=frame,
                    shop_expanded=cur_expanded,
                    label=f"装备格#{eq_slot}",
                )
                self._inspected_equip_cache[eq_slot] = eq_info
                self._equip_inspect_status[eq_slot] = "confirmed" if eq_info.name else "failed"
            if eq_info is not None and eq_info.kind == "operator":
                _safe_print(f"  [装备区误判] 装备格#{eq_slot} 详情为干员「{eq_info.name or '未知'}」，跳过该格")
                self._dump_equip_calib(frame, cur_expanded)
                continue
            eq_role = eq_info.equip_role if eq_info is not None else "any"
            eq_name = (eq_info.name if eq_info and eq_info.name else f"装备#{eq_slot}")
            transform_cov = self.resolve_transform_covenant(brain, eq_name)

            # 若装备区同时有其余槽位且当前为变形同构体或搭档装，预读其余槽位名称以识别『变形同构体 + 搭档装』同回合双穿联动
            if allow_inspect and len(candidates_eq) >= 2 and (eq_name == ISOMORPH_EQUIP_NAME or transform_cov is not None):
                for other_s in candidates_eq[1:3]:
                    if other_s not in self._inspected_equip_cache:
                        o_pt = self.geo.equip_slot_point(other_s, actor.w, actor.h, shop_expanded=cur_expanded)
                        self._inspected_equip_cache[other_s] = self.inspect_point_via_detail(
                            context,
                            controller,
                            actor,
                            o_pt,
                            expected_kind="equipment",
                            before_image=frame,
                            shop_expanded=cur_expanded,
                            label=f"装备格#{other_s}",
                        )
                        self._equip_inspect_status[other_s] = (
                            "confirmed" if self._inspected_equip_cache[other_s].name else "failed"
                        )
            pending_names = tuple(
                rd.name
                for s_k, rd in self._inspected_equip_cache.items()
                if s_k != eq_slot and s_k in cur_eq and rd is not None and rd.kind != "operator" and rd.name
            ) + tuple(
                nm
                for nm in (self._equip_inst_name(eq_b) for eq_b in brain.env.equip_bag)
                if nm and nm != eq_name
            )

            full_cells.update(
                c for c, m in self.board_unit_meta.items() if len(m.get("equips") or ()) >= 2
            )
            targets = self._select_equip_targets(
                brain,
                focus_fac,
                prefer_tank=(eq_role == "tank"),
                priority_ops=pri_ops,
                exclude_cells=full_cells,
                equip_name=eq_name,
                pending_equip_names=pending_names,
            )
            if not targets:
                break

            placed_this = False
            is_iso_combo = (
                eq_name == ISOMORPH_EQUIP_NAME
                or (
                    transform_cov is not None
                    and (
                        ISOMORPH_EQUIP_NAME in pending_names
                        or any(ISOMORPH_EQUIP_NAME in self._unit_worn_items(brain, nm_b) for nm_b in self.board_unit_records.values())
                    )
                )
            )
            max_targets = 8 if (eq_role == "special" or is_iso_combo) else 3
            for tc_cell, tc_name in targets[:max_targets]:
                if equip_locked:
                    tc_meta = self.board_unit_meta.get(tc_cell) or {}
                    if len(tc_meta.get("equips") or ()) >= 2:
                        full_cells.add(tc_cell)
                        continue
                tc_worn = self._unit_worn_items(brain, tc_name)
                if eq_name == ISOMORPH_EQUIP_NAME:
                    role_tag = " [变形同构体]"
                elif transform_cov is not None and (ISOMORPH_EQUIP_NAME in tc_worn or ISOMORPH_EQUIP_NAME in pending_names):
                    already_cov, _ = self._unit_covenant_status(brain, tc_name, transform_cov)
                    role_tag = f" [同构体转职→{'常规主C' if already_cov else f'补{transform_cov}'}]"
                elif eq_name == "谢拉格不融冰":
                    role_tag = " [不融冰→挂寒冷主C]"
                else:
                    role_tag = " [消耗神器]" if eq_role == "special" else (" [坦装→前排]" if eq_role == "tank" else (" [输出装]" if eq_role == "dps" else ""))
                _safe_print(
                    f"  [自动穿装] {eq_name}(格#{eq_slot}){role_tag} -> {tc_name}@({tc_cell[0]},{tc_cell[1]})"
                    + (" [主人指定优先]" if any(p == tc_name or (len(p) >= 2 and p in tc_name) for p in pri_ops) else "")
                )
                if not force and not self.read_manual_control()["auto_equip"]:
                    return equipped_cnt
                actor.equip_to_board_cell(eq_slot, tc_cell[0], tc_cell[1], shop_expanded=cur_expanded)
                after_frame = controller.post_screencap().wait().get()
                self._save_live_preview(after_frame, min_interval=0.0)
                cur_expanded = (
                    self.vision.is_shop_expanded(context, after_frame, ui_scale)
                    if context is not None
                    else cur_expanded
                )
                if equip_locked:
                    equipped_cnt += 1
                    frame = after_frame
                    self._consume_equipped_slot(eq_slot)
                    eq_elite = bool(eq_info is not None and eq_info.elite == 1)
                    prev_tc_meta = dict(self.board_unit_meta.get(tc_cell) or {})
                    prev_tc_len = len(prev_tc_meta.get("equips") or ())
                    prev_tc_elite = prev_tc_meta.get("elite")
                    self._record_cell_equipped(tc_cell, tc_name, eq_name, elite=eq_elite)
                    self._sync_shadow_equip_to_board(
                        brain,
                        equip_name=eq_name,
                        equip_elite=eq_elite,
                        target_name=tc_name,
                        target_elite=prev_tc_elite,
                        prev_equip_count=prev_tc_len,
                        force_skip_shadow=True,
                    )
                    cur_eq = self._locked_equip_slots()
                    placed_this = True
                    _safe_print(f"    -> ✅ 穿装成功！{eq_name} 已穿给 {tc_name}，剩余锁定装备={cur_eq}")
                    break
                after_eq = self._scan_equip_slots_safe(
                    after_frame,
                    shop_expanded=cur_expanded,
                    k=ui_scale,
                    occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                )
                if (eq_slot not in after_eq) or (len(after_eq) < len(cur_eq)):
                    equipped_cnt += 1
                    cur_eq = after_eq
                    self._last_detected_equip_occ = list(cur_eq)
                    frame = after_frame
                    self._inspected_equip_cache.clear()
                    self._equip_inspect_status.clear()
                    self._record_cell_equipped(
                        tc_cell,
                        tc_name,
                        eq_name,
                        elite=bool(eq_info is not None and eq_info.elite == 1),
                    )
                    placed_this = True
                    _safe_print(f"    -> ✅ 穿装成功！{eq_name} 已穿给 {tc_name}，剩余未穿装备={cur_eq}")
                    break
                # 装备格未减少：说明该干员已满 2 件装备或被主人手挪走了，标记跳过并换下一个主力
                full_cells.add(tc_cell)
                _safe_print(f"    -> ⏭️ {eq_name}(格#{eq_slot}) 未消耗（{tc_name} 可能已满 2 件），换下一个主力重试")
            if not placed_this:
                break
        self._save_ai_memory_snapshot(phase="自动穿装", ui_scale=ui_scale, min_interval=0.0)
        return equipped_cnt

    def _dump_equip_calib(self, image: Any, shop_expanded: bool) -> None:
        """在装备区发生干员误判时，将 5 个装备格预测坐标标注落盘，方便后续标定坐标排查。"""
        if image is None or not hasattr(image, "shape"):
            return
        try:
            import cv2

            canvas = image.copy()
            h, w = canvas.shape[:2]
            for s in range(5):
                pt = self.geo.equip_slot_point(s, w, h, shop_expanded=shop_expanded)
                cv2.circle(canvas, (pt.x, pt.y), 14, (0, 215, 255), 2)
                cv2.putText(canvas, f"#{s}", (pt.x - 10, max(16, pt.y - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1)
            out_path = self._preview_path.parent / f"equip_calib_{int(time.time())}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                buf.tofile(str(out_path))
        except Exception:
            pass

    def execute_manual_control(self, context: Any, controller: Any, raw_param: Any) -> dict[str, Any]:
        """执行控制台下发的手动纠正热指令，并在人工暂停期间安全让出触控并持续刷新实机画面。"""
        self.load_pending_memory_override()
        cfg = self._parse_param(raw_param)
        brain_mode = self._normalize_brain_mode(cfg.get("brain") or "onnx")
        model_path = str(cfg.get("model_path") or "models/best.onnx")
        dry_run = bool(cfg.get("dry_run", False))
        prefer_hotkeys = bool(cfg.get("prefer_hotkeys", True))
        ui_scale = float(cfg.get("ui_scale", 1.0))

        image = controller.post_screencap().wait().get()
        if image is None or getattr(image, "size", 0) == 0:
            return {"paused": False, "executed": [], "clicked_ready": False, "error": "empty_frame"}
        self._save_live_preview(image, min_interval=0.0)
        h, w = image.shape[:2]
        actor = NativeMaaActions(
            controller,
            self.geo,
            w,
            h,
            dry_run=dry_run,
            ui_scale=ui_scale,
            prefer_hotkeys=prefer_hotkeys,
        )
        cmds = self.pop_manual_commands()
        executed: list[str] = []
        clicked_ready = False

        if cmds:
            shop_exp = self.vision.is_shop_expanded(context, image, ui_scale) if context is not None else True
            for item in cmds:
                cname = str(item.get("cmd") or "").strip()
                if cname == "manual_equip":
                    eq_slot = max(0, min(4, int(item.get("eq_slot", 4))))
                    nx = max(0.02, min(0.98, float(item.get("norm_x", 0.5))))
                    ny = max(0.05, min(0.95, float(item.get("norm_y", 0.45))))
                    from agent.geometry import PixelPoint

                    tgt = PixelPoint(int(round(nx * w)), int(round(ny * h)))
                    _safe_print(f"[手动纠正 · 点图穿装] 拖动装备格#{eq_slot} -> 画面坐标 ({tgt.x}, {tgt.y})")
                    actor.equip_to_pixel(eq_slot, tgt, shop_expanded=shop_exp)
                    after = controller.post_screencap().wait().get()
                    self._save_live_preview(after, min_interval=0.0)
                    executed.append(f"manual_equip:{eq_slot}")
                elif cname == "equip_now":
                    focus_fac_mc = str(cfg.get("focus_faction") or "").strip() or None
                    eff_model_path = model_path
                    if brain_mode == "onnx" and eff_model_path == "auto":
                        eff_avoid_mc = (
                            cfg.get("avoid_covenants")
                            if ("avoid_covenants" in cfg and cfg.get("avoid_covenants") is not None)
                            else sorted(self.avoid_covenants)
                        )
                        eff_model_path, _ = self.resolve_specialist_model_path(
                            "models/best.onnx",
                            avoid_covenants=eff_avoid_mc,
                        )
                    if (
                        self._active_brain is not None
                        and self._active_brain.brain_mode == brain_mode
                        and (brain_mode != "onnx" or model_path == "auto" or self._active_brain.model_loaded_path is not None)
                    ):
                        brain = self._active_brain
                    else:
                        brain = self._get_brain(brain_mode, eff_model_path, focus_faction=focus_fac_mc)
                    cnt = self._auto_equip_remaining(
                        context,
                        controller,
                        actor,
                        brain,
                        model_path=eff_model_path,
                        shop_expanded=shop_exp,
                        ui_scale=ui_scale,
                        dry_run=dry_run,
                        max_equips=5,
                        force=True,
                    )
                    _safe_print(f"[手动纠正 · 立刻穿装] 本次共穿戴 {cnt} 件装备")
                    executed.append(f"equip_now:{cnt}")
                elif cname == "sync_board":
                    clear_board = bool(item.get("clear_board", True))
                    self.live_bench_slots.clear()
                    self.live_bench_meta.clear()
                    self._inspected_equip_cache.clear()
                    self._equip_inspect_status.clear()
                    self._inspected_shop_sig = None
                    self._shop_inspect_cache.clear()
                    self._shop_inspect_status.clear()
                    self._last_detected_bench_occ.clear()
                    self._last_detected_equip_occ.clear()
                    self._last_equip_readings.clear()
                    self._last_equip_readings_expanded = None
                    self._last_bench_readings.clear()
                    self._last_rem_deploy_corrected = None
                    if clear_board:
                        self.occupied_board_cells.clear()
                        self.board_unit_records.clear()
                        self.board_unit_meta.clear()
                        self._board_empty_fail_rounds.clear()
                        self._inspected_board_sig.clear()
                        self._pending_board_verify.clear()
                        self._last_planned_units = ()
                    self._swaps_done_by_round.clear()
                    fresh = controller.post_screencap().wait().get()
                    self._save_live_preview(fresh, min_interval=0.0)
                    _safe_print(
                        f"[手动纠正 · 重置记忆] 已清空过期整备/站位/装备缓存（clear_board={clear_board}），后续按最新实机画面重新同步！"
                    )
                    executed.append("sync_board")
                elif cname == "inspect_equips":
                    occ_eq = self._scan_equip_slots_safe(image, shop_expanded=shop_exp, k=ui_scale)
                    self._last_detected_equip_occ = list(occ_eq)
                    summary_items: list[str] = []
                    self._inspected_equip_cache.clear()
                    self._equip_inspect_status.clear()
                    for eq_s in occ_eq:
                        eq_pt = self.geo.equip_slot_point(eq_s, w, h, shop_expanded=shop_exp)
                        rd = self.inspect_point_via_detail(
                            context,
                            controller,
                            actor,
                            eq_pt,
                            expected_kind="equipment",
                            before_image=image,
                            shop_expanded=shop_exp,
                            label=f"装备格#{eq_s}",
                        )
                        self._inspected_equip_cache[eq_s] = rd
                        self._equip_inspect_status[eq_s] = "confirmed" if rd.name else "failed"
                        summary_items.append(f"#{eq_s}:{rd.name or '未知'}({rd.equip_role})")
                    _safe_print(f"[手动纠正 · 装备区盘点] {' | '.join(summary_items) if summary_items else '第 4 行暂无装备'}")
                    executed.append(f"inspect_equips:{len(occ_eq)}")
                elif cname == "skip_shop_round":
                    self._skip_shop_requested = True
                    _safe_print("[手动纠正 · 停买留钱] 已收到指令：本回合将跳过剩余买牌与刷新，保留资金给主人！")
                    executed.append("skip_shop_round")
                elif cname == "click_ready":
                    if clicked_ready or self.read_manual_control()["paused"]:
                        continue
                    # 取出指令后，查名或穿装期间可能收到新的暂停。
                    actor.before_input = self._check_auto_input
                    try:
                        actor.click_ready()
                    except _AutoInputStopped:
                        continue
                    finally:
                        actor.before_input = None
                    _safe_print("[手动纠正 · 确认开打] 已发送「准备就绪」")
                    clicked_ready = True
                    executed.append("click_ready")

        if cmds:
            self._save_ai_memory_snapshot(phase="手动纠正", ui_scale=ui_scale, min_interval=0.0)

        mc = self.read_manual_control()
        if mc["paused"] and not clicked_ready:
            now = time.monotonic()
            if now - self._last_pause_log_ts >= 6.0:
                self._last_pause_log_ts = now
                _safe_print("[人工接管暂停中] AI 已让出触控，主人可在模拟器自由手操或用控制台「点图穿装」，调完点「交还 AI」继续！")

        return {"paused": mc["paused"], "executed": executed, "clicked_ready": clicked_ready}

    @_guarded_action
    def execute_guarded_click(self, context: Any, controller: Any, raw_param: Any, box: Any) -> dict[str, Any]:
        """独立 OCR 兜底节点也要尊重热开关，选中与二次确认分别检查。"""
        step = self._parse_param(raw_param).get("step")
        if step not in ("ready", "bounty", "bounty_confirm", "bounty_second"):
            return {"clicked": False, "reason": "unknown_step"}
        setting = None if step == "ready" else "auto_pick_reward"
        if step == "bounty":
            self._bounty_selected_at = 0.0
        elif step != "ready":
            selected_at, self._bounty_selected_at = self._bounty_selected_at, 0.0
            if not selected_at or time.monotonic() - selected_at > 8:
                return {"clicked": False, "reason": "no_selection"}
        self._check_auto_input(setting)
        image = controller.post_screencap().wait().get()
        if image is None or not getattr(image, "size", 0):
            return {"clicked": False, "reason": "empty_frame"}
        from agent.geometry import PixelPoint
        h, w = image.shape[:2]
        if step == "ready":
            target = self.vision.read_ready_confirm_dialog(context, image)
        elif step == "bounty_confirm":
            x, y, bw, bh = tuple(box)
            target = PixelPoint(x + bw // 2, y + bh // 2) if bw > 0 and bh > 0 else None
        else:
            target = PixelPoint(w // 2, h // 2)
        if target is None:
            return {"clicked": False, "reason": "no_target"}
        actor = NativeMaaActions(controller, self.geo, w, h, before_input=lambda: self._check_auto_input(setting))
        actor.click(target, step)
        if step == "bounty":
            self._bounty_selected_at = time.monotonic()
        return {"clicked": True}

    def detect_reward_decision(self, context: Any, image: Any) -> tuple[bool, dict[str, Any]]:
        """检测是否弹出「战术决策 / 请选择奖励 / 装备补给 / 悬赏决策」三选一弹窗。"""
        self._save_live_preview(image, min_interval=1.0)
        mc = self.read_manual_control()
        if mc["paused"] or not mc["auto_pick_reward"]:
            return False, {}
        reading = self.vision.read_reward_decision_screen(context, image)
        if reading is None:
            return False, {}
        return True, {
            "kind": reading.kind,
            "title": reading.title,
            "top_option": reading.options[0].label if reading.options else "",
            "has_confirm": reading.confirm_point is not None,
        }

    @_guarded_action
    def execute_pick_reward(self, context: Any, controller: Any, raw_param: Any) -> dict[str, Any]:
        """智能评估并自动选择奖励道具/装备补给/悬赏决策三选一弹窗并点击确认选择。"""
        cfg = self._parse_param(raw_param)
        dry_run = bool(cfg.get("dry_run", False))
        image = controller.post_screencap().wait().get()
        if image is None or getattr(image, "size", 0) == 0:
            return {"picked": None, "reason": "empty_frame"}
        self._save_live_preview(image, min_interval=0.0)
        h, w = image.shape[:2]

        reading = self.vision.read_reward_decision_screen(context, image)
        if reading is None or not reading.options:
            return {"picked": None, "reason": "not_reward_screen"}

        best = reading.options[0]
        opt_summary = " | ".join(f"#{o.col_idx + 1}:{o.label}({o.score:.0f}分)" for o in reading.options)
        _safe_print(
            f"[StrongholdMAA 自动选奖励] 检测到「{reading.title or reading.kind}」| 候选=[{opt_summary}] "
            f"-> 自动选择「{best.label}」@{best.tap_point}"
        )

        if not dry_run:
            actor = NativeMaaActions(controller, self.geo, w, h, dry_run=False,
                                     before_input=lambda: self._check_auto_input("auto_pick_reward"))
            from agent.geometry import PixelPoint

            actor.click(PixelPoint(*best.tap_point), f"选中奖励:{best.label}")
            actor._sleep(550)
            after_img = controller.post_screencap().wait().get()
            self._save_live_preview(after_img, min_interval=0.0)
            after_reading = self.vision.read_reward_decision_screen(context, after_img) if after_img is not None else None
            btn_pt = after_reading.confirm_point if after_reading is not None else None
            if btn_pt is not None:
                actor.click(PixelPoint(*btn_pt), "确认选择奖励")
                actor._sleep(800)
            elif after_reading is not None:
                # 兼容双击确认型奖励卡：若未出现独立确认按钮且弹窗仍在，补点一次选中卡位
                actor.click(PixelPoint(*best.tap_point), "二次点击确认奖励")
                actor._sleep(800)

        self._last_reward_info = {
            "kind": reading.kind,
            "title": reading.title,
            "picked": best.label,
            "options": [o.label for o in reading.options],
        }
        self._save_ai_memory_snapshot(phase="自动选奖", min_interval=0.0)
        return {"picked": best.label, "kind": reading.kind, "score": best.score, "tap_point": best.tap_point}

    def _save_live_preview(self, image: Any, *, min_interval: float = 2.0) -> bool:
        """原子写入最新实机截屏到 debug/last_self_check.png（低开销快速压缩 + 大分辨率缩放预览，减负不拖慢模拟器）。"""
        if image is None or not hasattr(image, "shape") or getattr(image, "size", 0) == 0:
            return False
        now = time.monotonic()
        if min_interval > 0.0 and (now - self._last_preview_ts) < min_interval:
            return False
        try:
            import cv2

            dst_path = self._preview_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            out_img = image
            h, w = image.shape[:2]
            if w > 960:
                new_h = max(1, int(round(h * (960.0 / w))))
                out_img = cv2.resize(image, (960, new_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".png", out_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                return False
            tmp_path = dst_path.with_suffix(".tmp.png")
            buf.tofile(str(tmp_path))
            os.replace(str(tmp_path), str(dst_path))
            self._last_preview_ts = now
            return True
        except Exception:
            return False

    def detect_and_store_bans(self, context: Any, image: Any, *, force: bool = False) -> tuple[bool, set[str], set[str]]:
        # 已进入正式对局或本局确认页已扫过 Ban 表后，采用 6 秒低频节流，既避免反复命中饿死后续点击节点，又能兼顾连开下一局！
        now = time.monotonic()
        last_ban_ts = getattr(self, "_last_ban_scan_ts", 0.0)
        if not force and (self._last_turn_round >= 1 or self._ban_hit_once) and (now - last_ban_ts) < 6.0:
            return False, set(), set()
        self._last_ban_scan_ts = now
        self._save_live_preview(image, min_interval=2.0)
        hit, b_core, b_add = self.vision.read_ban_screen(context, image)
        if hit:
            self._ban_hit_once = True
        if hit and (b_core or b_add):
            self.match_banned_core = set(b_core)
            self.match_banned_add = set(b_add)
            for br in self._brains.values():
                br.set_banned_covenants(self.match_banned_core, self.match_banned_add)
            _safe_print(f"[StrongholdMAA] 已识别本局 Ban 阵营：核心={sorted(b_core)} | 附加={sorted(b_add)}")
            self._save_ai_memory_snapshot(phase="识别Ban表", min_interval=0.0)
        return hit, b_core, b_add

    def detect_strategy_screen(self, context: Any, image: Any) -> tuple[bool, dict[str, Any]]:
        """检测是否正处于「2/3选择策略」开局页面（受 auto_pick_strategy 独立开关与暂停锁控制，命中后交由头像识图+AI/规则自动选策）。"""
        self._save_live_preview(image, min_interval=1.0)
        mc = self.read_manual_control()
        if mc["paused"] or not mc["auto_pick_strategy"]:
            return False, {}
        is_page, cands, confirm_pt = self.vision.read_strategy_pick_screen(context, image)
        if not is_page:
            return False, {}
        cand_labels = [f"{c.name}({c.strategy_id})" for c in cands]
        self._last_strategy_cands = list(cand_labels)
        return True, {
            "candidates": cand_labels,
            "has_confirm": confirm_pt is not None,
        }

    @_guarded_action
    def execute_pick_strategy(
        self,
        context: Any,
        controller: Any,
        raw_param: Any,
        *,
        fallback_box: Any = None,
    ) -> dict[str, Any]:
        """在「2/3选择策略」页面读取候选策略，由当前选中的 AI（ONNX 或纯规则专家引擎）自主决定并点击确认！"""
        cfg = self._parse_param(raw_param)
        brain_mode = self._normalize_brain_mode(cfg.get("brain") or "onnx")
        model_path = str(cfg.get("model_path") or "models/best.onnx")
        focus_faction = str(cfg.get("focus_faction") or "").strip() or None
        dry_run = bool(cfg.get("dry_run", False))
        cfg_strategy = str(cfg.get("strategy_id") or "").strip()
        if "avoid_covenants" in cfg and cfg.get("avoid_covenants") is not None:
            cfg_avoid = cfg.get("avoid_covenants")
        else:
            cfg_avoid = sorted(DEFAULT_AVOID_COVENANTS)

        routed_fac: str | None = None
        if brain_mode == "onnx" and model_path == "auto":
            model_path, routed_fac = self.resolve_specialist_model_path(
                "models/best.onnx",
                avoid_covenants=(
                    sorted(self.avoid_covenants)
                    if "avoid_covenants" in self._override_locked_fields
                    else cfg_avoid
                ),
            )

        brain = self._get_brain(brain_mode, model_path, focus_faction=focus_faction)
        if "avoid_covenants" not in getattr(brain, "_override_locked_fields", ()):
            brain.set_avoid_covenants(cfg_avoid)
            self.avoid_covenants = set(brain.avoid_covenants)
        if self.match_banned_core and "banned_core" not in getattr(brain, "_override_locked_fields", ()):
            brain.set_banned_covenants(self.match_banned_core, self.match_banned_add)

        image = controller.post_screencap().wait().get()
        if image is None or getattr(image, "size", 0) == 0:
            return {"picked": None, "reason": "empty_frame"}
        self._save_live_preview(image, min_interval=0.0)
        h, w = image.shape[:2]
        is_page, cands, confirm_pt = self.vision.read_strategy_pick_screen(context, image)

        fallback_pt: tuple[int, int] | None = None
        if fallback_box is not None:
            try:
                bx = tuple(fallback_box)
                if len(bx) >= 4 and int(bx[2]) > 0 and int(bx[3]) > 0:
                    fallback_pt = (int(bx[0]) + int(bx[2]) // 2, int(bx[1]) + int(bx[3]) // 2)
            except Exception:
                fallback_pt = None

        if not is_page and fallback_pt is None:
            return {"picked": None, "reason": "not_strategy_page"}
        mc_strat = self.read_manual_control()
        if mc_strat["paused"] or not mc_strat["auto_pick_strategy"]:
            return {"picked": None, "reason": "paused"}

        self._strategy_attempts += 1
        attempt = self._strategy_attempts
        if fallback_box is not None and (attempt == 1 or attempt >= 3):
            self._dump_debug_image(image, "strategy_page")

        # 依据当前专精模型/阵营设置开局策略偏好池（2.8.01 炎国锁定『打包速递』；谢拉格优先『不融信念』；阿戈尔优先『崇高牺牲』）
        m_name = Path(model_path).name.lower()
        eff_fac = routed_fac or self._infer_model_focus_faction(model_path, focus_faction)
        is_yan_ai = (eff_fac == "炎") or ("yan" in m_name) or ("炎" in m_name)
        is_kjerag_ai = (eff_fac == "谢拉格") or ("kjerag" in m_name) or ("谢拉格" in m_name)
        is_aegir_ai = (eff_fac == "阿戈尔") or ("aegir" in m_name) or ("阿戈尔" in m_name)
        yan_blocked = ("炎" in self.match_banned_core) or ("炎" in brain.avoid_covenants)
        kjerag_blocked = ("谢拉格" in self.match_banned_core) or ("谢拉格" in brain.avoid_covenants)
        aegir_blocked = ("阿戈尔" in self.match_banned_core) or ("阿戈尔" in brain.avoid_covenants)
        is_auto_strategy = cfg_strategy.lower() in ("", "auto", "default")
        explicit_strategy = "" if is_auto_strategy else cfg_strategy

        preferred_ids = opening_preferences(
            model_path if brain_mode == "onnx" else "", eff_fac,
            set(self.match_banned_core) | set(brain.avoid_covenants),
        )

        def _pick_from_pool(pool: list[Any]) -> tuple[Any, float]:
            """在当前可用候选池内按「显式指定 -> 专精T0 -> 规则/ONNX大脑评分」挑出最优策略。"""
            picked = None
            score_v = 0.0
            if explicit_strategy:
                picked = next((c for c in pool if c.strategy_id == explicit_strategy), None)
            if picked is None and is_auto_strategy and is_yan_ai and not yan_blocked:
                picked = next(
                    (c for c in pool if c.strategy_id == "band_closeout" or "打包速递" in c.name or "拜松" in c.initiator),
                    None,
                )
                if picked is not None:
                    score_v = 10.0
            if picked is None and is_auto_strategy and is_kjerag_ai and not kjerag_blocked:
                picked = next(
                    (c for c in pool if c.strategy_id == "band_kjerag2" or "不融信念" in c.name or "耶拉" in c.initiator),
                    None,
                )
                if picked is not None:
                    score_v = 10.0
            if picked is None and is_auto_strategy and is_aegir_ai and not aegir_blocked:
                picked = next(
                    (c for c in pool if c.strategy_id == "band_clementia" or "崇高牺牲" in c.name or "克莱门莎" in c.initiator),
                    None,
                )
                if picked is not None:
                    score_v = 10.0
            if picked is None:
                cand_ids_p = [c.strategy_id for c in pool]
                best_id_p, score_v = brain.predict_opening_strategy(cand_ids_p, preferred_ids=preferred_ids)
                picked = next((c for c in pool if c.strategy_id == best_id_p), pool[0])
            return picked, score_v

        is_portrait_grid = bool(cands and all(getattr(c, "source", "ocr") == "portrait" for c in cands))
        scrolls_done = 0
        chosen_cand = None
        val = 0.0
        tap_x: int | None = None
        tap_y: int | None = None

        # ── 头像网格智能按需滚动扫描 + 详情核验确认闭环（兼顾规则脚本与 ONNX 模型，支持任意滚动与未解锁自动降级）──
        if is_portrait_grid:
            actor = NativeMaaActions(controller, self.geo, w, h, dry_run=dry_run,
                                     before_input=lambda: self._check_auto_input("auto_pick_strategy"))
            from agent.geometry import PixelPoint
            from agent.vision import ShopChangeDetector

            # 计算快停目标集合：显式指定 / 专精盟约 T0（常在下方盟约区需滚动寻找） / 通才首屏 T0（0次滚动秒选！）
            if explicit_strategy:
                fast_targets = {explicit_strategy}
                min_fast_hits = 1
            elif preferred_ids:
                fast_targets = {preferred_ids[0]}
                min_fast_hits = 1
            else:
                fast_targets = {"band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_bonus", "band_pith"}
                min_fast_hits = 2

            cur_page_cands: list[Any] = list(cands)
            cur_page_idx = 0
            all_by_id: dict[str, tuple[int, Any]] = {c.strategy_id: (0, c) for c in cur_page_cands}

            def _has_fast_targets() -> bool:
                avail_ids = set(all_by_id.keys()) - self._unavailable_strategies
                return len(avail_ids & fast_targets) >= min_fast_hits

            if not dry_run and not _has_fast_targets():
                prev_ids_set = {c.strategy_id for c in cur_page_cands}
                scroll_x = (
                    int(round(sum(c.tap_point[0] for c in cur_page_cands) / len(cur_page_cands)))
                    if cur_page_cands
                    else int(round(w * 0.72))
                )
                for s_i in range(5):
                    actor.drag_with_hold(
                        PixelPoint(scroll_x, int(round(h * 0.78))),
                        PixelPoint(scroll_x, int(round(h * 0.28))),
                        hold_start_ms=60,
                        move_ms=320,
                        hold_end_ms=100,
                        steps=6,
                        label=f"策略栏下翻#{s_i + 1}",
                    )
                    scrolls_done += 1
                    cur_page_idx += 1
                    actor._sleep(260)
                    sc_img = ShopChangeDetector.wait_for_stability(
                        lambda: controller.post_screencap().wait().get(),
                        timeout_sec=0.7,
                        threshold=2.0,
                        poll_interval_sec=0.08,
                    )
                    self._save_live_preview(sc_img, min_interval=0.0)
                    nxt_cands = self.vision.scan_strategy_grid_portraits(sc_img, detail_expanded=False)
                    if not nxt_cands:
                        nxt_cands = self.vision.scan_strategy_grid_portraits(sc_img, detail_expanded=True)
                    nxt_ids_set = {c.strategy_id for c in nxt_cands}
                    if nxt_cands:
                        cur_page_cands = nxt_cands
                        for c_n in nxt_cands:
                            all_by_id[c_n.strategy_id] = (cur_page_idx, c_n)
                    if _has_fast_targets():
                        break
                    if nxt_ids_set and nxt_ids_set == prev_ids_set:
                        break
                    prev_ids_set = nxt_ids_set

            all_pool = [item[1] for item in all_by_id.values()]
            self._last_strategy_cands = [f"{c.name}({c.strategy_id})" for c in all_pool]

            tried_in_call: set[str] = set()
            max_pick_tries = 1 if dry_run else 3
            for pick_try in range(max_pick_tries):
                avail_pool = [
                    c for c in all_pool
                    if c.strategy_id not in self._unavailable_strategies and c.strategy_id not in tried_in_call
                ] or all_pool
                chosen_cand, val = _pick_from_pool(avail_pool)
                tried_in_call.add(chosen_cand.strategy_id)

                # 若目标策略不在当前可见屏，平滑向上翻回对应屏并重扫获取最新精确圆心
                cur_hit = next((c for c in cur_page_cands if c.strategy_id == chosen_cand.strategy_id), None)
                if cur_hit is None and not dry_run and cur_page_idx > 0:
                    target_pg = all_by_id.get(chosen_cand.strategy_id, (0, chosen_cand))[0]
                    scroll_x = (
                        int(round(sum(c.tap_point[0] for c in cur_page_cands) / len(cur_page_cands)))
                        if cur_page_cands
                        else int(round(w * 0.62))
                    )
                    prefer_expanded = (pick_try > 0) or (confirm_pt is not None)
                    for back_i in range(max(1, cur_page_idx - target_pg + 2)):
                        actor.drag_with_hold(
                            PixelPoint(scroll_x, int(round(h * 0.28))),
                            PixelPoint(scroll_x, int(round(h * 0.78))),
                            hold_start_ms=60,
                            move_ms=320,
                            hold_end_ms=100,
                            steps=6,
                            label=f"策略栏回翻#{back_i + 1}",
                        )
                        cur_page_idx = max(0, cur_page_idx - 1)
                        actor._sleep(260)
                        bk_img = ShopChangeDetector.wait_for_stability(
                            lambda: controller.post_screencap().wait().get(),
                            timeout_sec=0.7,
                            threshold=2.0,
                            poll_interval_sec=0.08,
                        )
                        bk_cands = self.vision.scan_strategy_grid_portraits(bk_img, detail_expanded=prefer_expanded)
                        if not bk_cands:
                            bk_cands = self.vision.scan_strategy_grid_portraits(bk_img, detail_expanded=not prefer_expanded)
                        if bk_cands:
                            cur_page_cands = bk_cands
                            cur_hit = next((c for c in cur_page_cands if c.strategy_id == chosen_cand.strategy_id), None)
                            if cur_hit is not None:
                                break

                if cur_hit is not None:
                    chosen_cand = cur_hit
                tap_x, tap_y = chosen_cand.tap_point
                _safe_print(
                    f"[StrongholdMAA 自动选策·头像识图] 扫描 {len(all_pool)} 策略(翻页 {scrolls_done} 次) -> "
                    f"AI({brain.active_engine_name}) 选择「{chosen_cand.name}」({chosen_cand.strategy_id}, "
                    f"相似度={chosen_cand.score:.2f}, V={val:.2f}) @{chosen_cand.tap_point}"
                )
                if dry_run:
                    self.match_strategy_id = chosen_cand.strategy_id
                    brain.set_strategy(chosen_cand.strategy_id)
                    break

                actor.click(PixelPoint(tap_x, tap_y), f"选中策略头像:{chosen_cand.name}")
                actor._sleep(500)
                after_img = controller.post_screencap().wait().get()
                self._save_live_preview(after_img, min_interval=0.0)
                detail_sid, detail_confirm_pt, confirm_lit = self.vision.read_strategy_detail_panel(context, after_img)

                if detail_confirm_pt is not None and not confirm_lit:
                    _safe_print(
                        f"[StrongholdMAA 自动选策] 「{chosen_cand.name}」确认按钮未亮（未解锁或被禁用），自动切换次优策略重试！"
                    )
                    self._unavailable_strategies.add(chosen_cand.strategy_id)
                    # 右侧详情栏已展开，重扫左侧移位后的当前屏头像供下次重试精准点击
                    re_cands = self.vision.scan_strategy_grid_portraits(after_img, detail_expanded=True)
                    if re_cands:
                        cur_page_cands = re_cands
                        for c_r in re_cands:
                            all_by_id[c_r.strategy_id] = (cur_page_idx, c_r)
                        all_pool = [item[1] for item in all_by_id.values()]
                    continue

                if detail_sid and detail_sid != chosen_cand.strategy_id:
                    d_name, d_init, d_hp = self.vision.strategies_meta.get(detail_sid, (detail_sid, "", 25))
                    _safe_print(
                        f"[StrongholdMAA 自动选策] 右侧详情二次核验为「{d_name}」({detail_sid})，以实机详情为准同步"
                    )
                    chosen_cand = type(chosen_cand)(
                        strategy_id=detail_sid,
                        name=d_name,
                        initiator=d_init,
                        initial_hp=d_hp,
                        tap_point=chosen_cand.tap_point,
                        score=chosen_cand.score,
                        source="portrait+detail",
                    )

                self.match_strategy_id = chosen_cand.strategy_id
                brain.set_strategy(chosen_cand.strategy_id)
                if chosen_cand.strategy_id == "band_closeout":
                    self._closeout_cost = 9
                    self._closeout_used_round = 0
                    self._closeout_cost_settled_round = 0

                btn_pt = detail_confirm_pt or confirm_pt or fallback_pt
                if btn_pt is not None and btn_pt[0] > 0 and btn_pt[1] > 0:
                    actor.click(PixelPoint(*btn_pt), "确认开局策略")
                    actor._sleep(800)
                else:
                    actor.click(PixelPoint(tap_x, tap_y), "双击确认开局策略")
                    actor._sleep(800)
                break

            self._save_ai_memory_snapshot(phase="开局选策", min_interval=0.0)
            return {
                "picked": chosen_cand.strategy_id if chosen_cand else None,
                "picked_name": chosen_cand.name if chosen_cand else "",
                "value": val,
                "attempt": attempt,
                "scrolls": scrolls_done,
                "source": "portrait",
            }

        if attempt == 1:
            if cands:
                self._last_strategy_cands = [f"{c.name}({c.strategy_id})" for c in cands]
                chosen_cand, val = _pick_from_pool(cands)
                cand_summary = ", ".join(f"{c.name}({c.strategy_id})" for c in cands)
                _safe_print(
                    f"[StrongholdMAA 自动选策] 候选=[{cand_summary}] -> AI({brain.active_engine_name}) 选择「{chosen_cand.name}」"
                    f"({chosen_cand.strategy_id}, V={val:.2f})"
                )
                self.match_strategy_id = chosen_cand.strategy_id
                brain.set_strategy(chosen_cand.strategy_id)
                if chosen_cand.strategy_id == "band_closeout":
                    self._closeout_cost = 9
                    self._closeout_used_round = 0
                    self._closeout_cost_settled_round = 0
                tap_x, tap_y = chosen_cand.tap_point
            else:
                fx, fy = self.FLOW_STRATEGY_CELLS[0]
                tap_x, tap_y = int(round(fx * w / 1280.0)), int(round(fy * h / 720.0))
                _safe_print(f"[StrongholdMAA 自动选策] 策略卡为纯图标，点击首个策略格 ({tap_x}, {tap_y})")
        elif attempt == 2:
            tap_x, tap_y = None, None
            _safe_print("[StrongholdMAA 自动选策] 第 2 次直接点击确认选择（沿用当前选中策略）")
        else:
            cell_idx = (attempt - 2) % len(self.FLOW_STRATEGY_CELLS)
            fx, fy = self.FLOW_STRATEGY_CELLS[cell_idx]
            tap_x, tap_y = int(round(fx * w / 1280.0)), int(round(fy * h / 720.0))
            _safe_print(
                f"[StrongholdMAA 自动选策] 上次确认未生效（可能策略被禁用），换第 {cell_idx + 1} 个策略格重试 ({tap_x}, {tap_y})"
            )

        if not dry_run:
            actor = NativeMaaActions(controller, self.geo, w, h, dry_run=False,
                                     before_input=lambda: self._check_auto_input("auto_pick_strategy"))
            from agent.geometry import PixelPoint

            if tap_x is not None and tap_y is not None:
                actor.click(PixelPoint(tap_x, tap_y), f"选中策略:{chosen_cand.name if chosen_cand else '策略格'}")
                actor._sleep(500)
                # 选中后重新截屏查找确认按钮（部分界面需先点卡才会点亮/弹出「确认选择」按钮，纯图标页点格子后右侧会弹出详情）
                after_img = controller.post_screencap().wait().get()
                self._save_live_preview(after_img, min_interval=0.0)
                still_page, after_cands, confirm_after = self.vision.read_strategy_pick_screen(context, after_img)
                if chosen_cand is None and after_cands:
                    picked_detail = next((c for c in after_cands if c.tap_point[0] >= 0.7 * w), after_cands[0])
                    chosen_cand = picked_detail
                    self.match_strategy_id = chosen_cand.strategy_id
                    brain.set_strategy(chosen_cand.strategy_id)
                    _safe_print(f"[StrongholdMAA 自动选策] 详情面板识别为「{chosen_cand.name}」({chosen_cand.strategy_id})")
            else:
                still_page = is_page
                confirm_after = None

            btn_pt = confirm_after or confirm_pt or fallback_pt
            if btn_pt is not None:
                actor.click(PixelPoint(*btn_pt), "确认开局策略")
                actor._sleep(800)
            elif still_page and tap_x is not None and tap_y is not None:
                # 若无独立文字确认按钮，再补点一次该卡位（兼容双击确认）
                actor.click(PixelPoint(tap_x, tap_y), "双击确认开局策略")
                actor._sleep(800)

        self._save_ai_memory_snapshot(phase="开局选策", min_interval=0.0)
        return {
            "picked": chosen_cand.strategy_id if chosen_cand else None,
            "picked_name": chosen_cand.name if chosen_cand else "",
            "value": val,
            "attempt": attempt,
        }

    def reset_match_state(self) -> None:
        """一局结算后清空控制器跨回合缓存，并重置所有已初始化的大脑影子环境，准备自动连开下一局。"""
        self.match_banned_core = set()
        self.match_banned_add = set()
        self.match_strategy_id = None
        self._unavailable_strategies.clear()
        self.match_map_id = None
        self._manual_map_id = None
        self._map_vote_counts.clear()
        self.match_layers.clear()
        self.live_bench_slots.clear()
        self.live_bench_meta.clear()
        self.occupied_board_cells.clear()
        self._match_blocked_melee_cells.clear()
        self._match_blocked_ranged_cells.clear()
        self.board_unit_records.clear()
        self.board_unit_meta.clear()
        self._board_empty_fail_rounds.clear()
        self.unit_equipped_items.clear()
        self._swaps_done_by_round.clear()
        self._inspected_equip_cache.clear()
        self._equip_inspect_status.clear()
        self._inspected_shop_sig = None
        self._shop_inspect_cache.clear()
        self._shop_inspect_status.clear()
        self._last_equip_readings.clear()
        self._last_equip_readings_expanded = None
        self._last_bench_readings.clear()
        self._inspected_board_sig.clear()
        self._pending_board_verify.clear()
        self._last_board_verify_summary = None
        self._last_verify_issues = {}
        self._last_board_repair_summary = None
        self._board_repair_done_round = None
        self.live_bench_summon_slots.clear()
        self.summon_board_cells.clear()
        self._pending_brain_override = None
        self._clear_controller_override_locks()
        self._last_turn_round = 0
        self._last_observed_ocr_round = 0
        self._skip_shop_requested = False
        self._bounty_selected_at = 0.0
        self._ban_hit_once = False
        self._strategy_attempts = 0
        self._boss_push_done_round = None
        self._closeout_used_round = 0
        self._closeout_cost = 9
        self._closeout_cost_settled_round = 0
        self._last_detected_bench_occ.clear()
        self._last_detected_equip_occ.clear()
        self._last_planned_units = ()
        self._last_rem_deploy_corrected = None
        self._last_strategy_cands.clear()
        self._last_reward_info = None
        self._last_live_state = None
        self._last_posture = "blue_turtle"
        for br in self._brains.values():
            br.reset_for_new_match()

    def _dump_debug_image(self, image: Any, prefix: str) -> Path | None:
        """将开局/结算关键界面截屏保存到 debug 目录，异常吞掉避免影响主循环。"""
        try:
            import cv2

            out_path = self._preview_path.parent / f"{prefix}_{int(time.time())}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", image)
            if ok:
                buf.tofile(str(out_path))
                return out_path
        except Exception:
            pass
        return None

    def _read_settlement_result(self, context: Any, image: Any) -> str:
        """读取结算页左侧胜负标题（模拟完成 / 模拟中断）。"""
        from agent.geometry import PixelRect

        h, w = image.shape[:2]
        roi = PixelRect(int(65 * w / 1280), int(156 * h / 720), int(450 * w / 1280), int(160 * h / 720))
        try:
            boxes = self.vision._run_ocr(context, image, roi)
        except Exception:
            return "未识别"
        text = "".join(b.text.replace(" ", "") for b in boxes)
        if "中断" in text:
            return "模拟中断"
        if "模拟完" in text or "完成" in text:
            return "模拟完成"
        return "未识别"

    @_guarded_action
    def execute_match_flow(
        self,
        context: Any,
        controller: Any,
        raw_param: Any,
        box: Any = None,
    ) -> dict[str, Any]:
        """执行一局结束结算、返回主页、断线重连及自动开下一局引导点击。"""
        cfg = self._parse_param(raw_param)
        step = str(cfg.get("step") or "").strip()
        label = str(cfg.get("label") or step)
        dry_run = bool(cfg.get("dry_run", False))
        if self.read_manual_control()["paused"]:
            return {"step": step, "clicked": False, "reason": "paused"}

        image = controller.post_screencap().wait().get()
        if image is None or getattr(image, "size", 0) == 0:
            return {"step": step, "clicked": False, "reason": "empty_frame"}
        self._save_live_preview(image, min_interval=0.0)
        h, w = image.shape[:2]
        actor = NativeMaaActions(controller, self.geo, w, h, dry_run=dry_run, before_input=self._check_auto_input)

        if step == self._flow_last_step:
            self._flow_repeat += 1
        else:
            self._flow_last_step = step
            self._flow_repeat = 1

        res_label = ""
        hold_report = step == "settlement" and not cfg.get("auto_next", True)
        if step == "settlement" and not self._match_settled:
            res_label = self._read_settlement_result(context, image)
            self._matches_finished += 1
            self._match_results.append(res_label)
            wins = sum(1 for r in self._match_results if r == "模拟完成")
            losses = sum(1 for r in self._match_results if r == "模拟中断")
            _safe_print(
                f"[对局结算] 第 {self._matches_finished} 局结束：{res_label} | 最后休整回合 R{self._last_turn_round} | "
                f"策略={self.match_strategy_id or '未知'} | 本次累计 通关 {wins} / 中断 {losses}"
                + ("，保留报告并结束任务" if hold_report else "，返回主页准备下一局")
            )
            self.reset_match_state()
            self._match_settled = True
            cleanup_debug_cache(self._preview_path.parent)
            self._save_ai_memory_snapshot(phase=f"对局结算({res_label})", min_interval=0.0)

        if hold_report:
            return {"step": step, "clicked": False, "result": res_label, "reason": "report_kept"}

        if step == "confirm_info":
            hit, _, _ = self.detect_and_store_bans(context, image, force=True)
            if not hit:
                actor._sleep(1000)
                image2 = controller.post_screencap().wait().get()
                self._save_live_preview(image2, min_interval=0.0)
                self.detect_and_store_bans(context, image2, force=True)
                image = image2

        tap: tuple[int, int] | None = None
        if box is not None:
            try:
                bx = tuple(box)
                if len(bx) >= 4 and int(bx[2]) > 0 and int(bx[3]) > 0:
                    tap = (int(bx[0]) + int(bx[2]) // 2, int(bx[1]) + int(bx[3]) // 2)
            except Exception:
                tap = None
        if tap is None and step in self.FLOW_FALLBACK_TAPS:
            fx, fy = self.FLOW_FALLBACK_TAPS[step]
            tap = (int(round(fx * w / 1280.0)), int(round(fy * h / 720.0)))
        if tap is None:
            return {"step": step, "clicked": False, "reason": "no_point"}

        _safe_print(f"[自动开局] 第 {self._flow_repeat} 次点击『{label}』@{tap}")
        from agent.geometry import PixelPoint

        actor.click(PixelPoint(*tap), f"自动开局:{label}")

        if self._flow_repeat >= 6 and self._flow_repeat % 6 == 0:
            dump_p = self._dump_debug_image(image, f"flow_stuck_{step}")
            _safe_print(
                f"[自动开局警告] 步骤『{label}』({step}) 已连续点击 {self._flow_repeat} 次，"
                f"已保存截图 {dump_p}，等待 5 秒后重试"
            )
            actor._sleep(5000)

        return {
            "step": step,
            "clicked": True,
            "tap": tap,
            "repeat": self._flow_repeat,
            "result": res_label,
        }

    def resolve_specialist_model_path(
        self,
        default_model_path: str,
        models_dir: Path | None = None,
        *,
        avoid_covenants: Any = None,
    ) -> tuple[str, str | None]:
        """根据本局已识别的 Ban 阵营与主动避开阵营自动路由至可用的单阵营绝活模型（全被 Ban/避开时无缝回退至默认 best.onnx）。"""
        m_dir = models_dir or (_PROJECT_DIR / "models")
        avoid_set: set[str] = set()
        if isinstance(avoid_covenants, str):
            avoid_set = {x.strip() for x in avoid_covenants.replace("，", ",").split(",") if x.strip()}
        elif avoid_covenants is not None:
            avoid_set = {str(x).strip() for x in avoid_covenants if str(x).strip()}
        blocked = set(self.match_banned_core) | avoid_set
        if m_dir.is_dir():
            for faction, filenames in EXTENDED_SPECIALIST_MODEL_CANDIDATES:
                if faction in blocked:
                    continue
                for fname in filenames:
                    cand = m_dir / fname
                    if cand.is_file():
                        return str(cand), faction
        return default_model_path, None

    @staticmethod
    def _infer_model_focus_faction(model_path: str, focus_faction: str | None = None) -> str | None:
        if focus_faction:
            txt = str(focus_faction).strip()
            if txt and txt.lower() not in ("auto", "general", "none"):
                return txt
        raw_mp = str(model_path or "").strip()
        if raw_mp.lower().startswith("rule:"):
            sub = raw_mp.split(":", 1)[1].strip()
            if sub and sub.lower() not in ("auto", "general", "none"):
                return sub
            return None
        m_name = Path(raw_mp).name.lower()
        for faction, aliases in _MODEL_FACTION_ALIASES:
            if any(tok in m_name for tok in aliases):
                return faction
        for faction, filenames in EXTENDED_SPECIALIST_MODEL_CANDIDATES:
            if faction in m_name or any(Path(fn).stem.lower() in m_name for fn in filenames):
                return faction
        return None

    @staticmethod
    def _unit_deploy_priority(
        brain: OnnxStrongholdBrain,
        unit_name: str,
        focus_faction: str | None = None,
        *,
        need_healer: bool = False,
    ) -> float:
        """评估干员实机上场优先级（用于满员换人决策：高阶/精锐/专精阵营/急需医疗显著高于前期 1-2 阶过渡卡）。"""
        spec = brain.env.catalog.operators.get(unit_name)
        if spec is None:
            return 10.0
        score = float(spec.tier) * 12.0 + float(spec.normal_power) * 0.15
        if focus_faction and focus_faction in spec.core_covenants:
            score += 18.0
        if spec.is_healer:
            score += 6.0 + (28.0 if need_healer else 0.0)
        # 结合影子环境当前主力/精锐状态：若 RL 已经将其纳入 board 或已合精锐，大幅提权！
        on_shadow_board = [u for u in brain.env.board if u.spec.name == unit_name]
        on_shadow_bench = [u for u in brain.env.bench if u.spec.name == unit_name]
        if on_shadow_board:
            score += 10.0
            if any(u.elite for u in on_shadow_board):
                score += 18.0
        elif on_shadow_bench:
            score -= 6.0
            if any(u.elite for u in on_shadow_bench):
                score += 14.0
        # 自定义预设阵容大幅提权：确保预设主力优先上场、满员时主动换下过渡卡且绝不被当作弱势替补误卖
        preset = getattr(brain, "custom_preset", None)
        if isinstance(preset, dict):
            best_pri_bonus = 0.0
            for pu in preset.get("units") or ():
                if str(pu.get("name") or "") == unit_name:
                    p_key = str(pu.get("priority") or "must")
                    best_pri_bonus = max(best_pri_bonus, PRIORITY_DEPLOY_BONUS.get(p_key, 80.0))
            if best_pri_bonus > 0.0:
                score += best_pri_bonus
            elif unit_name in (preset.get("reserve_ops") or ()):
                score += RESERVE_DEPLOY_BONUS
        return score

    def _board_has_healer(self, brain: OnnxStrongholdBrain) -> bool:
        """检查当前已记录在场的干员中是否存在医疗干员。"""
        for nm in self.board_unit_records.values():
            spec = brain.env.catalog.operators.get(nm)
            if spec is not None and spec.is_healer:
                return True
        return False

    def _has_fengxu(self, brain: OnnxStrongholdBrain) -> bool:
        """检查我方场上或整备区/影子账本中是否已拥有炎阵营核心『风絮』。"""
        if any(nm == "风絮" for nm in self.board_unit_records.values()):
            return True
        if any(bn == "风絮" for _bs, bn in self.live_bench_slots):
            return True
        return any(u.spec.name == "风絮" for u in (brain.env.board + brain.env.bench))

    def _try_trigger_closeout_in_rest(
        self,
        context: Any,
        controller: Any,
        actor: NativeMaaActions,
        st: Any,
        brain: OnnxStrongholdBrain,
        *,
        eff_strategy: str,
        image: Any,
        ui_scale: float,
        dry_run: bool,
        capture_fn: Any,
    ) -> tuple[bool, str]:
        """
        实机执行拜松主动策略『打包速递(band_closeout)』黄金宏规则（「在获得了风絮之后每回合点一下」）：
          - 条件：本局策略为 band_closeout、已拥有风絮、本回合未点过、非晋升三选一、未满手牌、
            money >= _closeout_cost 且商店剩余未买干员 >= 3；
          - 动作：点击右上角主动策略图标（若有二次确认按钮一并确认），重新截图同步商店与备战席，消耗重置为 9。
        """
        if eff_strategy != "band_closeout":
            return False, ""
        cur_round = int(st.round_num or self._last_turn_round or 1)
        if self._closeout_used_round == cur_round:
            return False, ""
        if st.in_promo_pick or st.hand_full:
            return False, ""
        if not self._has_fengxu(brain):
            return False, ""
        if st.money is None or int(st.money) < int(self._closeout_cost):
            return False, ""

        unbought_ops = [
            c
            for _s, c in sorted(st.shop_cards.items())
            if (not c.bought) and c.kind == "operator" and c.name
        ]
        if len(unbought_ops) < 3:
            return False, ""

        op_names = [str(c.name) for c in unbought_ops]
        cost_before = int(self._closeout_cost)
        _safe_print(
            f"  [拜松·打包速递] R{cur_round} 已拥有「风絮」| 资金={st.money} >= 指令消耗={cost_before} | "
            f"商店未买干员={op_names} ({len(op_names)}名) -> 点击主动策略一键扫店！"
        )

        before_occ = (
            self.vision.detect_occupied_bench_slots(image, k=ui_scale)
            if (not dry_run and st.shop_expanded)
            else []
        )
        actor.use_active_strategy(label="打包速递(拜松)")
        self._closeout_used_round = cur_round
        act_lbl = f"主动策略:打包速递({cost_before}金->{len(op_names)}人)"

        if dry_run:
            self._closeout_cost = 9
            brain.sync_closeout_sweep(op_names, cost_paid=cost_before)
            return True, act_lbl

        after_img = capture_fn()
        self._save_live_preview(after_img, min_interval=0.0)
        after_st = self.vision.read_state(context, after_img, read_shop=True, k=ui_scale)
        after_ops = [
            c for c in after_st.shop_cards.values() if (not c.bought) and c.kind == "operator" and c.name
        ]
        swept = (
            after_st.in_promo_pick
            or len(after_ops) < len(unbought_ops)
            or (after_st.money is not None and st.money is not None and int(after_st.money) < int(st.money))
        )
        if not swept:
            confirm_pt = self.vision.find_active_strategy_confirm_point(context, after_img, before_image=image)
            if confirm_pt is not None:
                from agent.geometry import PixelPoint

                actor.click(PixelPoint(*confirm_pt), "确认主动策略:打包速递")
                actor._sleep(420)
                after_img = capture_fn()
                self._save_live_preview(after_img, min_interval=0.0)
                after_st = self.vision.read_state(context, after_img, read_shop=True, k=ui_scale)
                after_ops = [
                    c for c in after_st.shop_cards.values() if (not c.bought) and c.kind == "operator" and c.name
                ]
                swept = (
                    after_st.in_promo_pick
                    or len(after_ops) < len(unbought_ops)
                    or (after_st.money is not None and st.money is not None and int(after_st.money) < int(st.money))
                )
            elif not self.vision.is_no_funds_toast(context, after_img):
                if self.vision._detect_detail_diff_roi(image, after_img) is not None:
                    if hasattr(actor, "dismiss_detail_safe"):
                        actor.dismiss_detail_safe(
                            self.occupied_board_cells,
                            self.geo,
                            shop_expanded=bool(after_st.shop_expanded),
                        )
                    else:
                        actor.dismiss_detail()
                    after_img = capture_fn()
                    self._save_live_preview(after_img, min_interval=0.0)
                    after_st = self.vision.read_state(context, after_img, read_shop=True, k=ui_scale)

        if swept:
            self._closeout_cost = 9
            self._shop_inspect_cache.clear()
            self._shop_inspect_status.clear()
            self._inspected_shop_sig = None
            brain.sync_closeout_sweep(op_names, cost_paid=cost_before)
            if after_st.shop_expanded:
                after_occ = self._scan_bench_slots_safe(after_img, shop_expanded=True, k=ui_scale)
                new_slots = [s for s in after_occ if s not in before_occ]
                for idx_new, slot_new in enumerate(new_slots):
                    if idx_new < len(op_names):
                        self.live_bench_slots = [x for x in self.live_bench_slots if x[0] != slot_new]
                        self.live_bench_slots.append((slot_new, op_names[idx_new]))
                        self.live_bench_meta[slot_new] = {
                            "name": op_names[idx_new],
                            "elite": False,
                            "equips": [],
                            "confidence": 1.0,
                            "uncertain": False,
                            "inspect_status": "none",
                            "source": "closeout",
                        }
            brain.sync_live_state(
                after_st,
                banned_core=self.match_banned_core if self.match_banned_core else None,
                banned_add=self.match_banned_add if self.match_banned_add else None,
            )
            self._last_live_state = after_st
            _safe_print(
                f"    -> ✅ 打包速递扫店完成！指令消耗已重置为 9 金，剩余资金={after_st.money}"
            )
        else:
            _safe_print("    -> ⚠️ 点击主动策略后商店未变化（可能实际消耗高于估算），本回合不再重复点击")
        return True, act_lbl

    def _pick_swap_pair(
        self,
        brain: OnnxStrongholdBrain,
        focus_fac: str | None,
        skipped_bench_slots: set[int],
        cur_occ: list[int],
        dry_run: bool,
    ) -> tuple[int, str, float, tuple[int, int], str, float] | None:
        """
        为满员优胜劣汰筛选「同定位（近战换近战 / 远程换远程）且严禁拆掉场上唯一医疗」的换人组合。
        返回 (in_slot, in_name, in_score, out_cell, out_name, out_score) 或 None。
        """
        need_heal = not self._board_has_healer(brain)
        bench_cands = [
            (bs, bn, self._unit_deploy_priority(brain, bn, focus_fac, need_healer=need_heal))
            for bs, bn in self.live_bench_slots
            if bn and bs not in skipped_bench_slots and (dry_run or not cur_occ or bs in cur_occ)
        ]
        if not bench_cands or not self.board_unit_records:
            return None
        bench_cands.sort(key=lambda item: (item[2], item[0]), reverse=True)

        healer_cnt = sum(
            1
            for nm in self.board_unit_records.values()
            if (sp := brain.env.catalog.operators.get(nm)) is not None and sp.is_healer
        )

        for in_slot, in_name, in_score in bench_cands:
            in_spec = brain.env.catalog.operators.get(in_name)
            if in_spec is None:
                continue
            preset_targets = set((c, r) for c, r, _f in brain.get_preset_target_cells(in_name)) if hasattr(brain, "get_preset_target_cells") else set()
            preset_board_names = {
                str(u.get("name") or "")
                for u in ((getattr(brain, "custom_preset", None) or {}).get("units") or ())
            }
            # 若预设干员的目标格正被非预设过渡干员占用，优先撤回该占格干员让位！
            if preset_targets:
                squatters: list[tuple[float, str, tuple[int, int]]] = []
                for out_cell in preset_targets:
                    out_name = self.board_unit_records.get(out_cell)
                    if not out_name or out_name == in_name or out_name in preset_board_names:
                        continue
                    out_spec = brain.env.catalog.operators.get(out_name)
                    if out_spec is not None and out_spec.is_healer and healer_cnt <= 1 and not in_spec.is_healer:
                        continue
                    tile_q = brain.env.map_data.tiles.get(out_cell)
                    if tile_q is not None and in_spec.is_melee and tile_q.is_high:
                        continue
                    out_score = self._unit_deploy_priority(brain, out_name, focus_fac, need_healer=False)
                    if (in_score - out_score) >= 10.0:
                        squatters.append((out_score, out_name, out_cell))
                if squatters:
                    out_score, out_name, out_cell = min(squatters, key=lambda x: (x[0], x[1]))
                    return (in_slot, in_name, in_score, out_cell, out_name, out_score)
            eligible: list[tuple[float, str, tuple[int, int]]] = []
            for out_cell, out_name in self.board_unit_records.items():
                out_spec = brain.env.catalog.operators.get(out_name)
                if out_spec is not None and out_spec.is_melee != in_spec.is_melee:
                    continue
                if out_spec is not None and out_spec.is_healer and healer_cnt <= 1 and not in_spec.is_healer:
                    continue
                out_score = self._unit_deploy_priority(brain, out_name, focus_fac, need_healer=False)
                eligible.append((out_score, out_name, out_cell))
            if not eligible:
                continue
            out_score, out_name, out_cell = min(eligible, key=lambda x: (x[0], x[1]))
            if (in_score - out_score) >= 10.0 and in_name != out_name:
                return (in_slot, in_name, in_score, out_cell, out_name, out_score)
        return None

    @classmethod
    def _posture_for_round(cls, round_num: Any) -> str:
        """按回合判断实机站位阵型：首领回合（R14–R15）全员前压 boss_push，其余回合蓝门铁桶 blue_turtle。"""
        try:
            r = int(round_num or 0)
        except Exception:
            r = 0
        return "boss_push" if r in cls.BOSS_ROUNDS else "blue_turtle"

    def _is_unmerged_pair(self, brain: OnnxStrongholdBrain, unit_name: str) -> bool:
        """判断指定干员是否为尚未合成精锐的低本对子（场上+整备区同名普通干员不少于 2 个）。"""
        if not unit_name:
            return False
        try:
            non_elite_shadow = int(brain.env._count_non_elite(unit_name))
        except Exception:
            non_elite_shadow = 0
        if non_elite_shadow >= 2:
            return True
        if any(u.spec.name == unit_name and u.elite for u in (brain.env.board + brain.env.bench)):
            return False
        live_cnt = sum(1 for nm in self.board_unit_records.values() if nm == unit_name) + sum(
            1 for _s, nm in self.live_bench_slots if nm == unit_name
        )
        return live_cnt >= 2

    @staticmethod
    def _pick_free_bench_slot(occupied: Any) -> int | None:
        """从整备区 0–9 号位返回最靠左的空槽位序号，已满则返回 None。"""
        occ_set = set(occupied or ())
        for s in range(10):
            if s not in occ_set:
                return s
        return None

    def _try_recall_pair(
        self,
        actor: NativeMaaActions,
        brain: OnnxStrongholdBrain,
        out_cell: tuple[int, int],
        out_name: str,
        cur_occ: list[int],
        *,
        shop_expanded: bool,
        dry_run: bool,
        rescan_fn: Any = None,
    ) -> tuple[int | None, bool, list[int] | None]:
        """若被替换的场上干员是未合精锐对子且整备区有空位，则将其拖回整备区等三合一而非直接售出。"""
        if not self._is_unmerged_pair(brain, out_name):
            return None, shop_expanded, None
        occ_now = list(cur_occ) if cur_occ else [s for s, _ in self.live_bench_slots]
        free = self._pick_free_bench_slot(occ_now)
        if free is None:
            _safe_print(f"  [整备区已满] 无空位撤回对子 {out_name}，改为直接售出")
            return None, shop_expanded, None

        c, r = out_cell
        _safe_print(f"  [满员换人·保留对子] {out_name}@({c},{r}) 为未合精锐对子，撤回整备#{free} 等待三合一")
        actor.recall_from_board(c, r, free, shop_expanded=shop_expanded, unit_name=out_name)
        if dry_run or rescan_fn is None:
            return free, shop_expanded, None

        new_exp, occ_after = rescan_fn()
        if occ_after is None:
            _safe_print(f"  [撤回失败] 无法复扫整备区，改为直接售出 {out_name}")
            return None, new_exp, None
        new_slots = sorted(set(occ_after) - set(occ_now))
        if not new_slots:
            _safe_print(f"  [撤回失败] {out_name} 未出现在整备区，改为直接售出腾位")
            return None, new_exp, occ_after
        slot = free if free in new_slots else new_slots[0]
        return slot, new_exp, occ_after

    def _boss_reposition(
        self,
        actor: NativeMaaActions,
        brain: OnnxStrongholdBrain,
        planned: tuple[Any, ...],
        *,
        shop_expanded: bool,
        dry_run: bool,
        rescan_fn: Any = None,
        max_moves: int = 8,
    ) -> tuple[int, bool]:
        """首领回合全员前压：把已在场的干员按 boss_push 规划逐个拖到前压目标格。"""
        targets: dict[str, list[tuple[int, int, str]]] = {}
        for pu in planned:
            targets.setdefault(pu.unit.name, []).append((pu.col, pu.row, pu.facing))

        pending: list[tuple[tuple[int, int], str]] = []
        for cell, nm in list(self.board_unit_records.items()):
            cands = targets.get(nm) or []
            match_idx = next((i for i, (tc, tr, _tf) in enumerate(cands) if (tc, tr) == cell), None)
            if match_idx is not None:
                cands.pop(match_idx)
            else:
                pending.append((cell, nm))

        moves = 0
        for _pass in range(2):
            progressed = False
            for cell, nm in list(pending):
                cands = targets.get(nm) or []
                chosen_tgt = next(
                    (
                        (tc, tr, tf)
                        for (tc, tr, tf) in cands
                        if (tc, tr) not in self.board_unit_records and (tc, tr) not in self.occupied_board_cells
                    ),
                    None,
                )
                if chosen_tgt is None:
                    continue
                tc, tr, tf = chosen_tgt
                fc, fr = cell
                _safe_print(f"    -> [首领前压] {nm} ({fc},{fr}) -> ({tc},{tr}) 朝向={tf}")
                actor.move_board_unit(fc, fr, tc, tr, shop_expanded=shop_expanded, unit_name=nm)
                if not dry_run and rescan_fn is not None:
                    shop_expanded, _ = rescan_fn(last_deploy=(tc, tr, tf))
                self.board_unit_records.pop(cell, None)
                self.occupied_board_cells.discard(cell)
                old_meta = self.board_unit_meta.pop(cell, None)
                self.board_unit_records[(tc, tr)] = nm
                self.occupied_board_cells.add((tc, tr))
                self._set_board_unit_meta(
                    (tc, tr),
                    nm,
                    elite=(old_meta.get("elite") if old_meta else None),
                    facing=tf,
                    equips=(list(old_meta.get("equips") or []) if old_meta else []),
                    equip_items=(list(old_meta.get("equip_items") or []) if (old_meta and old_meta.get("equip_items") is not None) else None),
                    source="boss_push",
                    confidence=float(old_meta.get("confidence", 1.0)) if old_meta else 1.0,
                    uncertain=bool(old_meta.get("uncertain", False)) if old_meta else False,
                    inspect_status=str(old_meta.get("inspect_status", "none")) if old_meta else "none",
                )
                if not dry_run:
                    self._mark_board_cell_operated(cell, "", op_kind="vacate", round_num=self._last_turn_round)
                    self._mark_board_cell_operated((tc, tr), nm, op_kind="boss_push", round_num=self._last_turn_round)
                cands.remove(chosen_tgt)
                pending.remove((cell, nm))
                moves += 1
                progressed = True
                if moves >= max_moves:
                    break
            if moves >= max_moves or not progressed:
                break
        return moves, shop_expanded

    @staticmethod
    def _build_unit_candidate_cells(
        brain: OnnxStrongholdBrain,
        unit_name: str,
        planned: tuple[Any, ...],
        used_cells: set[tuple[int, int]],
        safe_fallback_cells: list[tuple[int, int, str]],
        *,
        preferred_cell: tuple[int, int] | None = None,
        prioritize_preferred: bool = False,
    ) -> list[tuple[int, int, str]]:
        """
        按干员近战/远程属性与真实地图地形生成最多 4 个合法落位候选：
          1. 优先匹配 TacticalPlacer 中同干员名（或同近/远程属性）的未占格；
          2. 远程高台干员严格优先地图高台格 H → 封锁/非路径安全格 → 兜底格，绝不抢近战前排路径格；
          3. 近战地面干员严格跳过高台格 H（否则必弹回），优先路径前排阻挡格 → 地面安全格！
        """
        spec = brain.env.catalog.operators.get(unit_name)
        is_melee = spec.is_melee if spec is not None else None
        is_defender = bool(
            spec is not None and (spec.profession == "重装" or spec.n_block >= 3 or spec.e_block >= 3)
        )
        map_data = brain.env.map_data
        candidates: list[tuple[int, int, str]] = []
        seen: set[tuple[int, int]] = set()

        def _is_sealed_cell(c: int, r: int) -> bool:
            t = map_data.tiles.get((c, r))
            return bool(t is not None and t.is_sealed_ground)

        def _push(c: int, r: int, f: str) -> None:
            if (c, r) in seen or (c, r) in used_cells:
                return
            tile = map_data.tiles.get((c, r))
            # 严格拦截当前地图上的不可部署障碍格（X/花坛/墙/雨伞等不在 map_data.tiles 中）以及近战禁上高台 H！
            if map_data.tiles and tile is None:
                return
            if tile is not None and is_melee is True and tile.is_high:
                return
            seen.add((c, r))
            candidates.append((c, r, f))

        # 00) 自定义预设阵容精确目标格（最高优先级；仍受障碍格与近战禁上高台 H 物理校验保护）
        if hasattr(brain, "get_preset_target_cells"):
            for pc_p, pr_p, pf_p in brain.get_preset_target_cells(unit_name):
                _push(pc_p, pr_p, pf_p)

        # 0) 满员换人同定位顶替时，优先复占刚卖人腾出的 100% 实机合法格（重装不优先复用封锁地面格，防止丧失阻挡！）
        if prioritize_preferred and preferred_cell is not None:
            pc, pr = preferred_cell
            ptile = map_data.tiles.get((pc, pr))
            if not (is_defender and ptile is not None and ptile.is_sealed_ground):
                if ptile is None or is_melee is None or (is_melee and not ptile.is_high) or ((not is_melee) and (ptile.is_high or ptile.is_sealed_ground)):
                    _push(pc, pr, "right")

        # 1) 精确匹配 TacticalPlacer 规划格（先同名，再同近/远程属性；重装跳过封锁地面格）
        for pu in planned:
            if pu.unit.name == unit_name:
                if is_defender and (getattr(pu, "is_sealed_ground", False) or _is_sealed_cell(pu.col, pu.row)):
                    continue
                _push(pu.col, pu.row, pu.facing)
        if is_melee is not None:
            for pu in planned:
                if pu.unit.is_melee == is_melee:
                    if is_defender and (getattr(pu, "is_sealed_ground", False) or _is_sealed_cell(pu.col, pu.row)):
                        continue
                    _push(pu.col, pu.row, pu.facing)
        else:
            for pu in planned:
                _push(pu.col, pu.row, pu.facing)

        # 2) 若刚撤下同定位干员空出 preferred_cell，可复用该合法格（重装不优先复用封锁地面格）
        if preferred_cell is not None:
            pc, pr = preferred_cell
            ptile = map_data.tiles.get((pc, pr))
            if not (is_defender and ptile is not None and ptile.is_sealed_ground):
                if ptile is None or is_melee is None or (is_melee and not ptile.is_high) or ((not is_melee) and (ptile.is_high or ptile.is_sealed_ground)):
                    _push(pc, pr, "right")

        # 3) 基于真实地图地形生成高台/地面专属安全候选
        if is_melee is False:
            # 远程干员：高台 H → 封锁地面 → 非路径安全地面（偏向中后排保护）
            for t in sorted(map_data.high_tiles, key=lambda x: (x.col, x.dist_to_blue)):
                _push(t.col, t.row, "right")
            for t in sorted(map_data.ground_safe_tiles, key=lambda x: (0 if x.is_sealed_ground else 1, x.col, x.dist_to_blue)):
                _push(t.col, t.row, "right")
            for t in sorted(map_data.ground_route_tiles, key=lambda x: (x.dist_to_blue, x.col)):
                _push(t.col, t.row, "right")
        elif is_melee is True:
            # 近战干员：路径阻挡格 → 非封锁安全地面格 →（重装仅在全场无其他合法格时才以封锁地面格兜底，绝不试高台格）
            for t in sorted(map_data.ground_route_tiles, key=lambda x: (x.dist_to_blue, -x.route_hits)):
                _push(t.col, t.row, "right")
            safe_key = (
                (lambda x: (1 if x.is_sealed_ground else 0, x.dist_to_blue, x.col))
                if is_defender
                else (lambda x: (x.dist_to_blue, x.col))
            )
            for t in sorted(map_data.ground_safe_tiles, key=safe_key):
                _push(t.col, t.row, "right")

        # 4) 通用安全兜底格
        for fc, fr, ff in safe_fallback_cells:
            _push(fc, fr, ff)

        if not candidates:
            for fc, fr, ff in safe_fallback_cells:
                tile = map_data.tiles.get((fc, fr))
                if map_data.tiles and tile is None:
                    continue
                if tile is not None and is_melee is True and tile.is_high:
                    continue
                candidates.append((fc, fr, ff))
                if len(candidates) >= 2:
                    break
        return candidates[:4]

    def _build_override_from_active_locks(self, src_brain: OnnxStrongholdBrain | None) -> dict[str, Any]:
        """将当前生效的控制器/源大脑覆盖锁状态导出为补丁字典，供切换创建新引擎实例时同步继承。"""
        locked = set(self._override_locked_fields)
        if not locked:
            return {}
        ovr: dict[str, Any] = {}
        if "map_id" in locked:
            mid = str(src_brain.env.map_data.map_id) if src_brain is not None else (self.match_map_id or "")
            if mid:
                ovr["map_id"] = mid
        if "round" in locked:
            rnd = int(src_brain.env.round_num) if src_brain is not None else (self._override_round or self._last_turn_round or 1)
            ovr["round"] = rnd
        if src_brain is not None:
            for sk in ("money", "level", "hp", "upgrade_cost", "refresh_cost", "free_refreshes", "frozen", "deploy_cap"):
                if sk in locked:
                    val = getattr(src_brain.env, sk, None)
                    if val is not None:
                        ovr[sk] = bool(val) if sk == "frozen" else int(val)
        if "strategy_id" in locked:
            ovr["strategy_id"] = str(src_brain.env.strategy_id or "") if src_brain is not None else (self.match_strategy_id or "")
        if "avoid_covenants" in locked:
            ovr["avoid_covenants"] = sorted(src_brain.avoid_covenants) if src_brain is not None else sorted(self.avoid_covenants)
        if "banned_core" in locked:
            ovr["banned_core"] = sorted(src_brain._match_banned_core) if src_brain is not None else sorted(self.match_banned_core)
        if "banned_add" in locked:
            ovr["banned_add"] = sorted(src_brain._match_banned_add) if src_brain is not None else sorted(self.match_banned_add)
        if "layers" in locked:
            ovr["layers"] = dict(src_brain.env.layers) if src_brain is not None else dict(self.match_layers)
            ovr["layers_replace"] = True
        def _export_unit_equips(
            meta: dict[str, Any],
            unit_name: str,
            unit_elite: bool,
            src_pool: list[Any],
        ) -> list[Any]:
            plain_eqs = [str(x).strip() for x in (meta.get("equips") or []) if str(x).strip()]
            raw_items = [
                it for it in (meta.get("equip_items") or [])
                if isinstance(it, dict) and str(it.get("name") or "").strip()
            ]
            if raw_items and len(raw_items) == len(plain_eqs) and all(
                str(it.get("name") or "").strip() == nm for it, nm in zip(raw_items, plain_eqs)
            ):
                return [
                    {"name": str(it["name"]).strip(), "elite": bool(it.get("elite", False))}
                    for it in raw_items[:2]
                ]
            if src_pool:
                cands = [(idx, u) for idx, u in enumerate(src_pool) if u.spec.name == unit_name]
                if cands:
                    best_idx, best_u = max(
                        cands,
                        key=lambda item: (
                            1 if bool(item[1].elite) == bool(unit_elite) else 0,
                            1 if [self._equip_inst_name(e) for e in item[1].equips] == plain_eqs else 0,
                            -item[0],
                        ),
                    )
                    src_pool.pop(best_idx)
                    if best_u.equips:
                        return [
                            {"name": self._equip_inst_name(e), "elite": bool(getattr(e, "elite", False))}
                            for e in best_u.equips[:2]
                            if self._equip_inst_name(e)
                        ]
            return list(plain_eqs[:2])

        if "board" in locked:
            b_entries: list[dict[str, Any]] = []
            src_board_pool = list(src_brain.env.board) if src_brain is not None else []
            for cell, nm in sorted(self.board_unit_records.items()):
                meta = self.board_unit_meta.get(cell) or {}
                u_elite = bool(meta.get("elite", False))
                b_entries.append(
                    {
                        "col": int(cell[0]),
                        "row": int(cell[1]),
                        "name": str(nm),
                        "elite": u_elite,
                        "facing": str(meta.get("facing") or "right"),
                        "equips": _export_unit_equips(meta, str(nm), u_elite, src_board_pool),
                        "occupied": True,
                    }
                )
            ovr["board"] = b_entries
        if "bench" in locked:
            src_bench_pool = list(src_brain.env.bench) if src_brain is not None else []
            bench_ovr_list: list[dict[str, Any]] = []
            for bs, bn in self.live_bench_slots:
                if not bn:
                    continue
                bmeta_lk = self.live_bench_meta.get(bs) or {}
                b_elite = bool(bmeta_lk.get("elite", False))
                bench_ovr_list.append(
                    {
                        "slot": int(bs),
                        "name": str(bn),
                        "elite": b_elite,
                        "equips": _export_unit_equips(bmeta_lk, str(bn), b_elite, src_bench_pool),
                        "occupied": True,
                    }
                )
            ovr["bench"] = bench_ovr_list
        if "equip_bag" in locked:
            ovr["equip_bag"] = [
                {
                    "slot": int(eq_s),
                    "name": str(rd.name),
                    "elite": bool(rd.elite == 1),
                    "role": str(rd.equip_role or "any"),
                    "occupied": True,
                }
                for eq_s, rd in sorted(self._inspected_equip_cache.items())
                if rd is not None and rd.name
            ]
        if "shop" in locked and src_brain is not None:
            ovr["shop_replace"] = True
            ovr["shop"] = [
                {
                    "slot": int(sc.slot),
                    "name": ("" if sc.bought else str(sc.name)),
                    "kind": str(sc.kind or "operator"),
                    "cost": int(sc.price),
                    "bought": bool(sc.bought),
                }
                for sc in src_brain.env.shop[:6]
            ]
        return ovr

    def _get_brain(self, mode: str, model_path: str, focus_faction: str | None = None) -> OnnxStrongholdBrain:
        norm_mode = self._normalize_brain_mode(mode)
        eff_focus = self._infer_model_focus_faction(model_path, focus_faction) if norm_mode == "rule" else None
        key = (norm_mode, "" if norm_mode == "rule" else model_path, eff_focus or "")
        if key not in self._brains:
            br = OnnxStrongholdBrain(
                brain_mode=norm_mode,
                model_path=model_path if norm_mode == "onnx" else None,
                focus_faction=eff_focus,
                data_dir=self.data_dir,
            )
            if self._pending_brain_override:
                pending = dict(self._pending_brain_override)
                prev_ocr_rnd = self._override_ocr_round
                prev_ovr_rnd = self._override_round
                if (
                    "round" not in pending
                    and "round_num" not in pending
                    and prev_ovr_rnd is not None
                    and int(prev_ovr_rnd) > 1
                ):
                    r_sync = max(1, min(15, int(prev_ovr_rnd)))
                    br.env.round_num = r_sync
                    br._last_synced_round = r_sync
                    br._refresh_wave_preview(r_sync)
                br.apply_memory_override(pending)
                if prev_ocr_rnd is not None and "round" in br._override_locked_fields:
                    br._override_ocr_round = max(
                        int(getattr(br, "_override_ocr_round", 0) or 0),
                        int(prev_ocr_rnd),
                    )
                self._sync_override_locks_from_brain(br)
                self._pending_brain_override = None
            elif self._override_locked_fields:
                src_brain = self._active_brain or (next(iter(self._brains.values())) if self._brains else None)
                sync_ovr = self._build_override_from_active_locks(src_brain)
                if sync_ovr:
                    prev_ovr_rnd = (
                        getattr(src_brain, "_override_round", self._override_round)
                        if src_brain is not None
                        else self._override_round
                    )
                    if (
                        "round" not in sync_ovr
                        and prev_ovr_rnd is not None
                        and int(prev_ovr_rnd) > 1
                    ):
                        r_sync = max(1, min(15, int(prev_ovr_rnd)))
                        br.env.round_num = r_sync
                        br._last_synced_round = r_sync
                        br._refresh_wave_preview(r_sync)
                    br.apply_memory_override(sync_ovr)
                    prev_ocr_rnd = (
                        getattr(src_brain, "_override_ocr_round", self._override_ocr_round)
                        if src_brain is not None
                        else self._override_ocr_round
                    )
                    if prev_ocr_rnd is not None and "round" in br._override_locked_fields:
                        br._override_ocr_round = max(
                            int(getattr(br, "_override_ocr_round", 0) or 0),
                            int(prev_ocr_rnd),
                        )
                    else:
                        br._override_ocr_round = prev_ocr_rnd
                    self._sync_override_locks_from_brain(br)
                elif self.avoid_covenants:
                    br.set_avoid_covenants(self.avoid_covenants)
            elif self.avoid_covenants:
                br.set_avoid_covenants(self.avoid_covenants)
            self._brains[key] = br
        self._active_brain = self._brains[key]
        self._active_brain.set_custom_preset(self.read_active_preset())
        return self._brains[key]

    def _maybe_unlock_override_on_round(self, round_num: int | None, brain: OnnxStrongholdBrain | None) -> None:
        """若实机回合推进已超越覆盖锁边界，主动解除控制器与影子大脑锁定状态。"""
        if round_num is None or self._override_round is None:
            return
        r_in = max(1, min(15, int(round_num)))
        locked = set(self._override_locked_fields)
        if "round" not in locked:
            if r_in != self._override_round:
                self._clear_controller_override_locks()
                if brain is not None:
                    brain.clear_memory_override()
            return
        unlock_ceil = max(self._override_round, self._override_ocr_round or 0)
        if r_in > unlock_ceil:
            self._clear_controller_override_locks()
            if brain is not None:
                brain.clear_memory_override()

    @staticmethod
    def _parse_param(raw_param: Any) -> dict[str, Any]:
        if isinstance(raw_param, dict):
            return raw_param
        if isinstance(raw_param, str) and raw_param.strip():
            try:
                return json.loads(raw_param)
            except Exception:
                return {}
        return {}

    def check_rest_phase(self, context: Any, image: Any) -> tuple[bool, dict[str, Any]]:
        self._save_live_preview(image, min_interval=1.2)
        self.load_pending_memory_override()
        st = self.vision.read_state(context, image, read_shop=False)
        if getattr(st, "round_num", None) is not None and int(st.round_num) > 0:
            self._last_observed_ocr_round = int(st.round_num)
        hit = bool(st.is_rest_phase and not st.is_ready)
        if self._active_brain is not None:
            self._maybe_unlock_override_on_round(st.round_num, self._active_brain)
            self._reconcile_live_state_with_locks(st, self._active_brain)
        else:
            if st.round_num is not None:
                self._maybe_unlock_override_on_round(st.round_num, None)
            self._reconcile_live_state_with_locks(st, None)
        self._last_live_state = st
        self._save_ai_memory_snapshot(phase="发现休整期" if hit else "等待休整期", min_interval=1.5)
        if not hit and context is not None:
            now = time.monotonic()
            if (now - self._last_wait_log_ts) >= 4.0:
                self._last_wait_log_ts = now
                _safe_print(
                    f"[等待休整期] 画面={st.width}x{st.height} | 顶部横幅={st.raw_banner or '空'} | "
                    f"右上按钮={st.raw_ready or '空'} | 已就绪={st.is_ready}"
                )
        detail = {
            "round": st.round_num,
            "is_rest_phase": st.is_rest_phase,
            "is_ready": st.is_ready,
            "banner": st.raw_banner,
            "ready_text": st.raw_ready,
        }
        return hit, detail

    def run_screen_self_check(self, context: Any, image: Any, *, ui_scale: float = 1.0) -> dict[str, Any]:
        if image is None or getattr(image, "size", 0) == 0:
            _safe_print("[StrongholdMAA 自检失败] 未能获取到游戏画面截屏（请确认窗口未最小化或 ADB 连接正常）")
            return {"error": "empty_frame"}
        # 立即保存当前截屏供前端预览与排查分辨率/ROI 坐标使用（imencode + 原子替换）
        self._save_live_preview(image, min_interval=0.0)
        self.load_pending_memory_override()

        st = self.vision.read_state(context, image, read_shop=True, k=ui_scale)
        if getattr(st, "round_num", None) is not None and int(st.round_num) > 0:
            self._last_observed_ocr_round = int(st.round_num)
        if self._active_brain is not None:
            self._maybe_unlock_override_on_round(st.round_num, self._active_brain)
            self._reconcile_live_state_with_locks(st, self._active_brain)
        else:
            if st.round_num is not None:
                self._maybe_unlock_override_on_round(st.round_num, None)
            self._reconcile_live_state_with_locks(st, None)
        self._last_live_state = st
        if not self.match_map_id and "map_id" not in self._override_locked_fields:
            det_map, _, _ = self.vision.recognize_board_map(image, shop_expanded=st.shop_expanded)
            if det_map:
                self.match_map_id = det_map
                if self._active_brain is not None:
                    self._active_brain.set_map(det_map)
        locked_chk = set(self._override_locked_fields)
        if self._active_brain is not None:
            locked_chk |= set(getattr(self._active_brain, "_override_locked_fields", ()) or ())
        if st.shop_expanded and "bench" not in locked_chk:
            self._last_detected_bench_occ = list(self._scan_bench_slots_safe(image, shop_expanded=True, k=ui_scale))
        if "equip_bag" not in locked_chk:
            self._last_detected_equip_occ = list(
                self._scan_equip_slots_safe(
                    image,
                    shop_expanded=st.shop_expanded,
                    k=ui_scale,
                    occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                )
            )

        report = {
            "resolution": f"{st.width}x{st.height}",
            "is_rest_phase": st.is_rest_phase,
            "is_ready": st.is_ready,
            "shop_expanded": st.shop_expanded,
            "round": st.round_num,
            "money": st.money,
            "level": st.level,
            "upgrade_cost": st.upgrade_cost,
            "frozen": st.frozen,
            "hand_full": st.hand_full,
            "remaining_deploy": st.remaining_deploy,
            "raw_banner": st.raw_banner,
            "raw_ready": st.raw_ready,
            "shop_cards": {s: f"{c.name}({c.kind})" for s, c in sorted(st.shop_cards.items())},
        }
        _safe_print(f"[StrongholdMAA 自检报告] {json.dumps(report, ensure_ascii=False)}")
        self._save_ai_memory_snapshot(phase="画面自检", min_interval=0.0)
        return report

    @_guarded_action
    def execute_rest_turn(self, context: Any, controller: Any, raw_param: Any) -> dict[str, Any]:
        cfg = self._parse_param(raw_param)
        brain_mode = self._normalize_brain_mode(cfg.get("brain") or "onnx")
        model_path = str(cfg.get("model_path") or "models/best.onnx")
        focus_faction = str(cfg.get("focus_faction") or "").strip() or None
        dry_run = bool(cfg.get("dry_run", False))
        auto_ready = bool(cfg.get("auto_ready", True))
        prefer_hotkeys = bool(cfg.get("prefer_hotkeys", True))
        ui_scale = float(cfg.get("ui_scale", 1.0))
        max_steps = int(cfg.get("max_actions_per_round", 28))
        cfg_strategy = cfg.get("strategy_id") or self.match_strategy_id
        if "avoid_covenants" in cfg and cfg.get("avoid_covenants") is not None:
            cfg_avoid = cfg.get("avoid_covenants")
        else:
            cfg_avoid = sorted(DEFAULT_AVOID_COVENANTS)

        routed_faction: str | None = None
        if brain_mode == "onnx" and model_path == "auto":
            routed_path, routed_faction = self.resolve_specialist_model_path(
                "models/best.onnx",
                avoid_covenants=(
                    sorted(self.avoid_covenants)
                    if "avoid_covenants" in self._override_locked_fields
                    else cfg_avoid
                ),
            )
            model_path = routed_path
            if routed_faction is not None:
                _safe_print(f"[StrongholdMAA 绝活路由] 本局未 Ban「{routed_faction}」，自动挂载专精模型：{Path(model_path).name}")

        brain = self._get_brain(brain_mode, model_path, focus_faction=focus_faction)
        brain.begin_rest_turn()
        self.load_pending_memory_override()
        self._match_settled = False
        self._strategy_attempts = 0
        self._flow_last_step = ""
        self._flow_repeat = 0
        locked_init = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
        cfg_map = self._manual_map_id or cfg.get("map_id") or self.match_map_id
        if "avoid_covenants" not in locked_init:
            brain.set_avoid_covenants(cfg_avoid)
            self.avoid_covenants = set(brain.avoid_covenants)
        if cfg_strategy and "strategy_id" not in locked_init:
            brain.set_strategy(str(cfg_strategy))
        if cfg_map and str(cfg_map) in brain.env.catalog.maps:
            if "map_id" not in locked_init:
                brain.set_map(str(cfg_map))
            self.match_map_id = str(cfg_map)
        active_preset_init = self.read_active_preset()
        brain.set_custom_preset(active_preset_init)
        preset_log = (
            f" | 预设={active_preset_init.get('name')}({active_preset_init.get('mode')},{len(active_preset_init.get('units') or ())}人)"
            if active_preset_init
            else ""
        )
        _safe_print(
            f"[StrongholdMAA] 休整回合启动 | 引擎={brain.active_engine_name} | 策略={getattr(brain.env, 'strategy_id', '') or cfg_strategy or '默认'} | "
            f"地图={self.match_map_id or cfg_map or '默认'} | 避开阵营={sorted(brain.avoid_covenants)}{preset_log} | dry_run={dry_run} | hotkeys={prefer_hotkeys} | auto_ready={auto_ready}"
        )

        actions_taken: list[str] = []
        # 常规回合默认蓝门铁桶（blue_turtle），首领回合（R14–R15）自动切换全员前压（boss_push）
        chosen_posture = "blue_turtle"
        boss_announced = False
        last_w, last_h = 1920, 1080
        actor: NativeMaaActions | None = None
        last_state: Any = None
        entered_valid_rest = False
        prev_sig: tuple[Any, ...] | None = None
        stale_count = 0
        paused_mid_turn = False
        # 实机没有可靠的卖装备手势。其他跳过的动作在本次采购内临时屏蔽。
        blocked_actions: set[int] = {ACT_SELL_EQUIP}
        equip_actions = {ACT_EQUIP_DPS, ACT_EQUIP_TANK}
        bench_sales = set(range(ACT_SELL_START, ACT_SELL_START + 10))
        upgrade_check: dict[str, Any] | None = None
        uncertain_level: int | None = None
        prev_shop_names: set[str] = set()
        last_act_was_op_buy = False
        allow_promo_overtime = False
        unaffordable_guard_hits = 0
        auto_free_full_bench_sells = 0
        full_bench_buy_guard_hits = 0

        def _capture_frame():
            return controller.post_screencap().wait().get()

        def _still_in_rest() -> bool:
            if dry_run:
                return True
            self._check_auto_input()
            fresh = _capture_frame()
            if fresh is None or getattr(fresh, "size", 0) == 0:
                return False
            check = self.vision.read_state(context, fresh, read_shop=False, k=ui_scale)
            return bool(check.is_rest_phase and not check.is_ready and not (
                last_state and last_state.round_num and check.round_num
                and check.round_num != last_state.round_num
            ))

        for step_idx in range(max_steps + 3):
            if step_idx >= max_steps and not allow_promo_overtime:
                break
            # 步间实时消费外部写入的 memory_override.json，并重置防死循环签名防误熔断
            if self.load_pending_memory_override() is not None:
                prev_sig = None
                stale_count = 0

            # 每步决策前实时响应控制台「人工暂停接管 / 手动纠正热指令 / 预设阵容热切换」
            brain.set_custom_preset(self.read_active_preset())
            mc_step = self.read_manual_control()
            if mc_step["pending_commands"] and not dry_run:
                res_mc = self.execute_manual_control(context, controller, cfg)
                if res_mc.get("clicked_ready"):
                    paused_mid_turn = True
                    break
                mc_step = self.read_manual_control()
            if mc_step["paused"] and not dry_run:
                _safe_print("  [人工接管] 检测到暂停信号，立即中断本回合自动操作让出触控！")
                paused_mid_turn = True
                break
            # 旧帧只可用于正常结束采购；截屏失败、已就绪或切入战斗时立即失效。
            last_state = None
            # 每次决策前使用画面稳定检测拿清晰帧（dry_run 下单次快速取帧）
            if dry_run:
                image = _capture_frame()
            else:
                image = ShopChangeDetector.wait_for_stability(
                    _capture_frame,
                    timeout_sec=0.8,
                    threshold=2.0,
                    poll_interval_sec=0.06,
                )
            if image is None or getattr(image, "size", 0) == 0:
                _safe_print("  [截屏异常] 本步未获取到有效游戏画面，跳过当前步以防崩溃")
                break
            last_h, last_w = image.shape[:2]
            self._save_live_preview(image, min_interval=0.8)
            if actor is None or actor.w != last_w or actor.h != last_h:
                actor = NativeMaaActions(
                    controller,
                    self.geo,
                    last_w,
                    last_h,
                    dry_run=dry_run,
                    ui_scale=ui_scale,
                    prefer_hotkeys=prefer_hotkeys,
                    before_input=self._check_auto_input,
                )

            st = self.vision.read_state(context, image, read_shop=True, k=ui_scale)
            if getattr(st, "round_num", None) is not None and int(st.round_num) > 0:
                self._last_observed_ocr_round = int(st.round_num)
            if not st.is_rest_phase or st.is_ready:
                break
            # 若处于休整期但商店被收起或开场「获得+X」动画遮挡导致读不到卡面，先等开场自动展开动画播完再决定是否点击，杜绝连点把商店关掉！
            if not dry_run and not self._skip_shop_requested and (not st.shop_expanded or (step_idx == 0 and not st.shop_cards and not st.in_promo_pick)):
                if step_idx == 0 and not st.shop_expanded:
                    actor._sleep(450)
                    image = _capture_frame()
                    if image is None or getattr(image, "size", 0) == 0:
                        break
                    self._save_live_preview(image, min_interval=0.0)
                    st = self.vision.read_state(context, image, read_shop=True, k=ui_scale)
                    if getattr(st, "round_num", None) is not None and int(st.round_num) > 0:
                        self._last_observed_ocr_round = int(st.round_num)
                    if not st.is_rest_phase or st.is_ready:
                        break
                if not st.shop_expanded or (step_idx == 0 and not st.shop_cards and not st.in_promo_pick):
                    for _retry_open in range(2):
                        if not st.shop_expanded and not st.in_promo_pick and _retry_open == 0:
                            actor.ensure_shop_open(False)
                            actor._sleep(260)
                        else:
                            actor._sleep(450)
                        image = _capture_frame()
                        if image is None or getattr(image, "size", 0) == 0:
                            raise _AutoInputStopped("展开商店时截图失败")
                        self._save_live_preview(image, min_interval=0.0)
                        st = self.vision.read_state(context, image, read_shop=True, k=ui_scale)
                        if getattr(st, "round_num", None) is not None and int(st.round_num) > 0:
                            self._last_observed_ocr_round = int(st.round_num)
                        if not st.is_rest_phase or st.is_ready:
                            break
                        if st.shop_expanded and (st.shop_cards or st.in_promo_pick):
                            break
                if not st.is_rest_phase or st.is_ready:
                    break

            locked_now = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
            # 检测到开启新一局（回合数回退），清空跨回合已占格、地图与拜松打包速递状态缓存（受 round/board/bench 覆盖锁保护）
            if st.round_num is not None:
                unlock_ceil = max(
                    self._override_round or 0,
                    self._override_ocr_round or 0,
                    int(brain.env.round_num),
                )
                round_locked_protected = bool(
                    "round" in locked_now
                    and self._override_round is not None
                    and int(st.round_num) <= unlock_ceil
                )
                if round_locked_protected:
                    eff_rnd = int(brain.env.round_num)
                    self._last_turn_round = eff_rnd
                    chosen_posture = self._posture_for_round(eff_rnd)
                else:
                    is_rollback = self._last_turn_round > 0 and st.round_num < self._last_turn_round
                    is_round_changed = self._last_turn_round > 0 and st.round_num != self._last_turn_round
                    if is_rollback:
                        self._closeout_used_round = 0
                        self._closeout_cost = 9
                        self._closeout_cost_settled_round = 0
                    if (st.round_num == 1 and self._last_turn_round != 1) or is_rollback:
                        if "board" not in locked_now:
                            self.occupied_board_cells.clear()
                            self._match_blocked_melee_cells.clear()
                            self._match_blocked_ranged_cells.clear()
                            self.board_unit_records.clear()
                            self.board_unit_meta.clear()
                            self._board_empty_fail_rounds.clear()
                            self.unit_equipped_items.clear()
                            self._inspected_board_sig.clear()
                            self._pending_board_verify.clear()
                            self._last_board_verify_summary = None
                            self._last_verify_issues = {}
                            self._last_board_repair_summary = None
                            self._board_repair_done_round = None
                            self.summon_board_cells.clear()
                            self._last_planned_units = ()
                        if "bench" not in locked_now:
                            self.live_bench_slots.clear()
                            self.live_bench_meta.clear()
                            self.live_bench_summon_slots.clear()
                            self._last_detected_bench_occ.clear()
                        if "equip_bag" not in locked_now:
                            self._inspected_equip_cache.clear()
                            self._equip_inspect_status.clear()
                            self._last_detected_equip_occ.clear()
                            self._last_equip_readings.clear()
                            self._last_equip_readings_expanded = None
                        if "shop" not in locked_now:
                            self._inspected_shop_sig = None
                            self._shop_inspect_cache.clear()
                            self._shop_inspect_status.clear()
                        self._swaps_done_by_round.clear()
                        self._last_rem_deploy_corrected = None
                        self._last_posture = "blue_turtle"
                        if not (self._manual_map_id or cfg.get("map_id")) and "map_id" not in locked_now:
                            self.match_map_id = None
                            self._map_vote_counts.clear()
                    elif is_round_changed:
                        if "board" not in locked_now:
                            self._inspected_board_sig.clear()
                        if "shop" not in locked_now:
                            self._inspected_shop_sig = None
                            if not bool(st.frozen):
                                self._shop_inspect_cache.clear()
                                self._shop_inspect_status.clear()
                            else:
                                for s_k in list(self._shop_inspect_cache.keys()):
                                    cached_rd_k, cached_st_k = self._shop_inspect_cache[s_k]
                                    cur_c_k = st.shop_cards.get(s_k)
                                    is_new_high_conf = bool(
                                        cached_rd_k is not None
                                        and cur_c_k is not None
                                        and cur_c_k.name
                                        and not cur_c_k.uncertain
                                        and float(getattr(cur_c_k, "confidence", 1.0)) >= 0.85
                                        and cur_c_k.name != cached_rd_k.name
                                    )
                                    if (
                                        cached_st_k != "confirmed"
                                        or (cur_c_k is not None and cur_c_k.bought)
                                        or is_new_high_conf
                                    ):
                                        self._shop_inspect_cache.pop(s_k, None)
                                        self._shop_inspect_status.pop(s_k, None)
                    if (
                        str(cfg_strategy or "") == "band_closeout"
                        and self._closeout_cost_settled_round > 0
                        and st.round_num > self._closeout_cost_settled_round + 1
                    ):
                        missed_r = (st.round_num - 1) - self._closeout_cost_settled_round
                        self._closeout_cost = max(0, self._closeout_cost - missed_r)
                        self._closeout_cost_settled_round = st.round_num - 1
                    self._last_turn_round = st.round_num
                    chosen_posture = self._posture_for_round(st.round_num)
                    if chosen_posture == "boss_push" and not boss_announced:
                        _safe_print(f"  [首领回合] R{st.round_num} 切换全员前压阵型 boss_push")
                        boss_announced = True

            # 未手动固定地图且未被 override 锁定时，基于官方 10 地图视觉参考自动识别真实地图 ID
            eff_map = self._manual_map_id or self.match_map_id or cfg.get("map_id")
            if not dry_run and not eff_map and "map_id" not in locked_now:
                det_map, det_sc, det_gap = self.vision.recognize_board_map(image, shop_expanded=st.shop_expanded)
                if det_map:
                    locked_map, votes = self._try_lock_detected_map(det_map, det_sc, det_gap, brain=brain)
                    if locked_map:
                        eff_map = det_map
                        _safe_print(
                            f"  [自动识图] 已锁定本局官方地图：{det_map} "
                            f"({brain.env.map_data.name} | 误差={det_sc:.2f}, 分差={det_gap:.1f}, 票数={votes})"
                        )
                    else:
                        _safe_print(
                            f"  [自动识图·待复核] 候选地图 {det_map} "
                            f"(误差={det_sc:.2f}, 分差={det_gap:.1f}, 第 {votes}/2 票)"
                        )
            # 若本局开局策略尚未知（如主人手选进局），自动通过右上角策略头像秒认并同步给大脑
            if step_idx == 0 and not dry_run and not cfg_strategy and not self.match_strategy_id and "strategy_id" not in locked_now:
                det_sid, det_ssc, det_smg = self.vision.read_active_strategy_portrait(image, ui_scale=ui_scale)
                if det_sid:
                    self.match_strategy_id = det_sid
                    brain.set_strategy(det_sid)
                    s_nm = self.vision.strategies_meta.get(det_sid, (det_sid, "", 25))[0]
                    _safe_print(
                        f"  [自动识策] 已识别右上角策略头像：「{s_nm}」({det_sid} | 相似度={det_ssc:.2f}, 分差={det_smg:.2f})"
                    )
            entered_valid_rest = True
            last_state = st
            if not dry_run:
                self._check_auto_input()
            if self._skip_shop_requested:
                self._skip_shop_requested = False
                # 采购可以跳过，但部署必须基于本回合最新等级、人口和地图。
                brain.sync_live_state(st, map_id=None if "map_id" in locked_now else self.match_map_id)
                self._reconcile_live_state_with_locks(st, brain)
                _safe_print("  [手动纠正] 响应「本回合停买留钱」，结束采购并保留当前资金！")
                break

            # 升本动画可能先扣费后更新本数。等待期间绝不插入买牌、刷新等新动作。
            if uncertain_level is not None and st.level is not None and st.level > uncertain_level:
                blocked_actions.discard(ACT_UPGRADE)
                uncertain_level = None
            if upgrade_check is not None:
                old_level, old_money = upgrade_check["level"], upgrade_check["money"]
                if st.level is not None and old_level is not None and st.level > old_level:
                    _safe_print(f"  [升本已确认] {old_level} 本 → {st.level} 本")
                    upgrade_check = None
                else:
                    if old_money is not None and st.money is not None and st.money < old_money:
                        upgrade_check["spent"] = True
                    if st.level == old_level and old_level is not None and not st.upgrade_pending:
                        upgrade_check["unchanged"] += 1
                    upgrade_check["waits"] += 1
                    if upgrade_check["waits"] < 3:
                        actor._sleep(300)
                        continue
                    if upgrade_check["unchanged"] >= 2 and not upgrade_check["spent"] and not st.upgrade_pending:
                        brain.block_upgrade_this_round()
                        _safe_print("  [升本校验失败] 多帧本数未提升且未见扣费，停止本回合升本")
                    else:
                        # 扣费或 OCR 不稳定时只在本数恢复前抑制重复扣费。
                        uncertain_level = old_level
                        blocked_actions.add(ACT_UPGRADE)
                        _safe_print("  [升本待复核] 本数或扣费读数不一致，暂停重复升本，等待画面更新")
                    prev_sig = None
                    upgrade_check = None

            # 商店卡位识别不清/漏识时：遍历全部不确定槽位单击弹出详情栏核实真实名称（点空闲棋盘格安全关闭，跨步保持状态）
            if "shop" not in locked_now and not st.in_promo_pick:
                eff_theme_st = str(getattr(st, "theme", "terminal") or "terminal")
                eff_rnd_sig = int(
                    brain.env.round_num
                    if "round" in locked_now
                    else (st.round_num if st.round_num is not None else (self._last_turn_round or 0))
                )
                if self._inspected_shop_sig is not None:
                    sig_rnd = self._inspected_shop_sig[0] if len(self._inspected_shop_sig) >= 1 else None
                    sig_theme = self._inspected_shop_sig[1] if len(self._inspected_shop_sig) >= 2 else None
                    if (sig_rnd != eff_rnd_sig and not bool(st.frozen)) or (sig_theme != eff_theme_st):
                        self._shop_inspect_cache.clear()
                        self._shop_inspect_status.clear()
                        self._inspected_shop_sig = None
                for s_cached in list(self._shop_inspect_cache.keys()):
                    cached_rd, cached_st = self._shop_inspect_cache[s_cached]
                    cur_c = st.shop_cards.get(s_cached)
                    cur_vis = st.shop_slot_visuals.get(s_cached) if isinstance(getattr(st, "shop_slot_visuals", None), dict) else None
                    if (cur_c is not None and cur_c.bought) or (cur_c is None and cur_vis is None):
                        self._shop_inspect_cache.pop(s_cached, None)
                        self._shop_inspect_status.pop(s_cached, None)
                        continue
                    if (
                        cached_rd is not None
                        and cur_c is not None
                        and cur_c.name
                        and not cur_c.uncertain
                        and float(getattr(cur_c, "confidence", 1.0)) >= 0.85
                        and cur_c.name != cached_rd.name
                    ):
                        self._shop_inspect_cache.pop(s_cached, None)
                        self._shop_inspect_status.pop(s_cached, None)
                        continue
                    norm_r_c = self.geo.shop_card_norm_rect(s_cached, last_w, last_h, ui_scale, theme=eff_theme_st)
                    if cached_st == "confirmed" and cached_rd is not None:
                        st.shop_cards[s_cached] = ShopSlotReading(
                            slot=s_cached,
                            name=cached_rd.name,
                            kind=cached_rd.kind,
                            bought=False,
                            tap_point=(cur_c.tap_point if (cur_c is not None and cur_c.tap_point is not None) else cached_rd.tap_point),
                            price=(cur_c.price if (cur_c is not None and cur_c.price is not None) else cached_rd.price),
                            confidence=float(cached_rd.confidence),
                            norm_rect=norm_r_c,
                            uncertain=False,
                            inspect_status="confirmed",
                        )
                        if isinstance(getattr(st, "shop_slot_visuals", None), dict):
                            st.shop_slot_visuals[s_cached] = {
                                "slot": s_cached,
                                "name": cached_rd.name,
                                "kind": cached_rd.kind,
                                "confidence": round(float(cached_rd.confidence), 4),
                                "uncertain": False,
                                "inspect_status": "confirmed",
                                "norm_rect": norm_r_c,
                            }
                        if s_cached in st.uncertain_shop_slots:
                            st.uncertain_shop_slots = [x for x in st.uncertain_shop_slots if x != s_cached]
                        self._shop_inspect_status[s_cached] = "confirmed"
                    elif cached_st == "failed":
                        if cur_c is not None:
                            cur_c.uncertain = True
                            cur_c.inspect_status = "failed"
                            if cur_c.norm_rect is None:
                                cur_c.norm_rect = norm_r_c
                        if isinstance(getattr(st, "shop_slot_visuals", None), dict) and s_cached in st.shop_slot_visuals:
                            st.shop_slot_visuals[s_cached]["uncertain"] = True
                            st.shop_slot_visuals[s_cached]["inspect_status"] = "failed"
                        self._shop_inspect_status[s_cached] = "failed"

            if (
                not dry_run
                and st.shop_expanded
                and not st.in_promo_pick
                and "shop" not in locked_now
                and st.uncertain_shop_slots
                and mc_step.get("click_inspect_uncertain", True)
            ):
                eff_theme_st = str(getattr(st, "theme", "terminal") or "terminal")
                eff_rnd_sig = int(
                    brain.env.round_num
                    if "round" in locked_now
                    else (st.round_num if st.round_num is not None else (self._last_turn_round or 0))
                )
                for u_slot in list(st.uncertain_shop_slots):
                    if self._shop_inspect_cache.get(u_slot, (None, ""))[1] in ("confirmed", "failed"):
                        continue
                    old_card = st.shop_cards.get(u_slot)
                    if old_card is not None and old_card.tap_point is not None:
                        from agent.geometry import PixelPoint

                        tap_p = PixelPoint(*old_card.tap_point)
                    else:
                        tap_p = self.geo.shop_card_tap(u_slot, last_w, last_h, ui_scale, theme=eff_theme_st)
                    rd_card = self.inspect_point_via_detail(
                        context,
                        controller,
                        actor,
                        tap_p,
                        expected_kind=None,
                        before_image=image,
                        shop_expanded=st.shop_expanded,
                        label=f"商店卡位#{u_slot}",
                    )
                    norm_r_u = self.geo.shop_card_norm_rect(u_slot, last_w, last_h, ui_scale, theme=eff_theme_st)
                    if rd_card.name and rd_card.kind:
                        new_card = ShopSlotReading(
                            slot=u_slot,
                            name=rd_card.name,
                            kind=rd_card.kind,
                            bought=False,
                            tap_point=(tap_p.x, tap_p.y),
                            price=(old_card.price if old_card is not None else None),
                            confidence=float(rd_card.confidence),
                            norm_rect=norm_r_u,
                            uncertain=False,
                            inspect_status="confirmed",
                        )
                        st.shop_cards[u_slot] = new_card
                        if isinstance(getattr(st, "shop_slot_visuals", None), dict):
                            st.shop_slot_visuals[u_slot] = {
                                "slot": u_slot,
                                "name": rd_card.name,
                                "kind": rd_card.kind,
                                "confidence": round(float(rd_card.confidence), 4),
                                "uncertain": False,
                                "inspect_status": "confirmed",
                                "norm_rect": norm_r_u,
                            }
                        st.uncertain_shop_slots = [x for x in st.uncertain_shop_slots if x != u_slot]
                        self._shop_inspect_status[u_slot] = "confirmed"
                        self._shop_inspect_cache[u_slot] = (new_card, "confirmed")
                        self._inspected_shop_sig = (eff_rnd_sig, eff_theme_st)
                    else:
                        if old_card is not None:
                            old_card.uncertain = True
                            old_card.inspect_status = "failed"
                            if old_card.norm_rect is None:
                                old_card.norm_rect = norm_r_u
                        if isinstance(getattr(st, "shop_slot_visuals", None), dict):
                            vis_old = dict(st.shop_slot_visuals.get(u_slot) or {})
                            vis_old.update(
                                {
                                    "slot": u_slot,
                                    "name": vis_old.get("name", old_card.name if old_card else ""),
                                    "kind": vis_old.get("kind", old_card.kind if old_card else ""),
                                    "confidence": round(float(rd_card.confidence), 4),
                                    "uncertain": True,
                                    "inspect_status": "failed",
                                    "norm_rect": norm_r_u,
                                }
                            )
                            st.shop_slot_visuals[u_slot] = vis_old
                        self._shop_inspect_status[u_slot] = "failed"
                        self._shop_inspect_cache[u_slot] = (old_card, "failed")
                        self._inspected_shop_sig = (eff_rnd_sig, eff_theme_st)

            if step_idx == 0 and not dry_run and not st.in_promo_pick:
                # 若 HUD 可放人口显示本地棋盘超记（常见于三合一/撤退后残留幽灵格），优先标疑重复同名或未详情确认格位
                if (
                    st.remaining_deploy is not None
                    and "board" not in locked_now
                    and int(getattr(brain.env, "deploy_cap", 0) or 0) > 0
                ):
                    all_b_cells = sorted(self.occupied_board_cells | set(self.board_unit_records.keys()))
                    hud_dep = max(0, int(brain.env.deploy_cap) - max(0, int(st.remaining_deploy)))
                    if len(all_b_cells) > hud_dep:
                        name_cnt: dict[str, int] = {}
                        for bc in all_b_cells:
                            bnm = str(self.board_unit_records.get(bc, "") or "")
                            if bnm:
                                name_cnt[bnm] = name_cnt.get(bnm, 0) + 1
                        dup_names = {k_n for k_n, v_n in name_cnt.items() if v_n >= 2}
                        for bc in all_b_cells:
                            bnm = str(self.board_unit_records.get(bc, "") or "")
                            bmeta = self.board_unit_meta.get(bc) or {}
                            if dup_names and bnm not in dup_names:
                                continue
                            if str(bmeta.get("source") or "") == "detail_panel" and not dup_names:
                                continue
                            self._set_board_unit_meta(bc, bnm, uncertain=True, inspect_status="uninspected")
                self._verify_operated_board_cells(
                    context,
                    controller,
                    actor,
                    image,
                    shop_expanded=st.shop_expanded,
                    round_num=int(st.round_num or self._last_turn_round or 0),
                    brain=brain,
                    remaining_deploy=st.remaining_deploy,
                    allow_fallback_last_rem=True,
                )
                self._inspect_uncertain_board_cells(
                    context,
                    controller,
                    actor,
                    image,
                    shop_expanded=st.shop_expanded,
                    round_num=int(st.round_num or self._last_turn_round or 0),
                    brain=brain,
                    remaining_deploy=st.remaining_deploy,
                )

            # 只读视觉扫槽（整备区 + 装备区遮挡/占用），不触控也不受 dry_run / auto_equip 拦截；已被 override 锁定时跳过防止泄漏视觉读数
            if st.shop_expanded and not st.in_promo_pick and "bench" not in locked_now:
                self._last_detected_bench_occ = list(self._scan_bench_slots_safe(image, shop_expanded=True, k=ui_scale))
            if not st.in_promo_pick and "equip_bag" not in locked_now:
                self._last_detected_equip_occ = list(
                    self._scan_equip_slots_safe(
                        image,
                        shop_expanded=st.shop_expanded,
                        k=ui_scale,
                        occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                    )
                )

            # 强证据 C（跨步上下文补证）：若上一步刚买了干员，紧接着商店突然变成 1–3 张全无标价、同阶(>=2)纯干员，
            # 且卡名几乎全部换新（普通商店买 1 张卡绝不可能凭空刷出 2–3 张全新无价卡），强制识别为三合一免费三选一！
            if (
                last_act_was_op_buy
                and not st.in_promo_pick
                and "shop" not in locked_now
                and st.shop_cards
            ):
                cur_unbought = [
                    c for _s, c in sorted(st.shop_cards.items())
                    if (not c.bought) and c.name
                ]
                if 1 <= len(cur_unbought) <= 3 and all(
                    c.kind == "operator" and (c.price is None or c.price == 0) for c in cur_unbought
                ):
                    tiers_c = {
                        self.vision.matcher.op_tiers.get(c.name, 0) for c in cur_unbought
                    }
                    new_cards_cnt = sum(1 for c in cur_unbought if c.name not in prev_shop_names)
                    need_new = 2 if len(cur_unbought) >= 2 else 1
                    if len(tiers_c) == 1 and next(iter(tiers_c)) >= 2 and new_cards_cnt >= need_new:
                        st.in_promo_pick = True
                        reindexed_cards: dict[int, ShopSlotReading] = {}
                        reindexed_vis: dict[int, dict[str, Any]] = {}
                        for idx_c, old_c in enumerate(cur_unbought[:3]):
                            p_slot = 3 + idx_c
                            reindexed_cards[p_slot] = ShopSlotReading(
                                slot=p_slot,
                                name=old_c.name,
                                kind="operator",
                                bought=False,
                                tap_point=old_c.tap_point,
                                price=0,
                                confidence=old_c.confidence,
                                norm_rect=old_c.norm_rect,
                                uncertain=old_c.uncertain,
                                inspect_status=old_c.inspect_status,
                            )
                            reindexed_vis[p_slot] = {
                                "slot": p_slot,
                                "name": old_c.name,
                                "kind": "operator",
                                "confidence": round(float(old_c.confidence), 4),
                                "uncertain": bool(old_c.uncertain),
                                "inspect_status": old_c.inspect_status,
                                "norm_rect": old_c.norm_rect,
                            }
                        st.shop_cards = reindexed_cards
                        st.shop_slot_visuals = reindexed_vis
                        st.uncertain_shop_slots = [
                            p_s for p_s, p_c in reindexed_cards.items() if p_c.uncertain
                        ]
                        _safe_print(
                            f"  [晋升识别·跨步补证] 检测到买牌后商店突变为 {len(reindexed_cards)} 张无价同阶干员，已自动锁定为 0 金免费三选一！"
                        )

            if step_idx >= max_steps and not st.in_promo_pick:
                break
            eff_map_sync = self._manual_map_id or self.match_map_id or cfg.get("map_id")
            brain.sync_live_state(
                st,
                map_id=(None if "map_id" in locked_now else (str(eff_map_sync) if eff_map_sync else None)),
                banned_core=self.match_banned_core if self.match_banned_core else None,
                banned_add=self.match_banned_add if self.match_banned_add else None,
            )
            self._reconcile_live_state_with_locks(st, brain)
            locked_after_sync = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
            if getattr(st, "hp", None) is not None and "hp" not in locked_after_sync:
                brain.env.hp = max(0, int(st.hp))
                if brain.env.hp > brain.env.max_hp:
                    brain.env.max_hp = brain.env.hp
            if getattr(st, "covenant_layers", None) and "layers" not in locked_after_sync:
                for cov_k, cov_v in st.covenant_layers.items():
                    if cov_k in brain.env.catalog.cov_index:
                        val_l = max(0, int(cov_v))
                        brain.env.layers[cov_k] = val_l
                        if val_l > 0:
                            self.match_layers[cov_k] = val_l

            # 防死循环熔断：非晋升态连续 2 步无变化立即进部署；晋升三选一态放宽至 3 步防止动画延迟/腾格误跳过免费高阶神卡！
            cur_sig = (
                st.money,
                st.level,
                st.upgrade_cost,
                st.frozen,
                st.upgrade_pending,
                bool(st.in_promo_pick),
                tuple((s, c.name, c.bought) for s, c in sorted(st.shop_cards.items())),
                st.free_refreshes, st.hand_full, st.remaining_deploy,
                tuple(sorted(self._last_detected_bench_occ)),
                tuple(sorted(self._last_detected_equip_occ)),
                tuple(sorted(self.live_bench_slots)),
                tuple(sorted(self.board_unit_records.items())),
                tuple(sorted((name, tuple(items)) for name, items in self.unit_equipped_items.items())),
                tuple(sorted(blocked_actions)),
            )
            stale_limit = 3 if st.in_promo_pick else 2
            if not dry_run and prev_sig is not None and cur_sig == prev_sig:
                stale_count += 1
                if stale_count >= stale_limit:
                    _safe_print(
                        f"  [防死循环熔断] 连续 {stale_limit} 步资金、商店、阵容及装备均未变化，立即结束采购进入部署！"
                    )
                    break
            else:
                stale_count = 0
            prev_sig = cur_sig
            allow_promo_overtime = bool(st.in_promo_pick)

            # 拜松『打包速递(band_closeout)』实机自动触发：已拥有风絮 + 本回合未点过 + 资金够 + 商店未买干员 >= 3 时先一键扫店！
            if "strategy_id" in locked_after_sync:
                eff_strat_now = str(getattr(brain.env, "strategy_id", "") or cfg_strategy or "")
            else:
                eff_strat_now = str(cfg_strategy or getattr(brain.env, "strategy_id", "") or "")
            closeout_fired, closeout_lbl = self._try_trigger_closeout_in_rest(
                context,
                controller,
                actor,
                st,
                brain,
                eff_strategy=eff_strat_now,
                image=image,
                ui_scale=ui_scale,
                dry_run=dry_run,
                capture_fn=_capture_frame,
            )
            if closeout_fired:
                actions_taken.append(closeout_lbl)
                prev_sig = None
                stale_count = 0
                self._last_planned_units = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
                self._save_ai_memory_snapshot(phase=f"已执行:{closeout_lbl}", ui_scale=ui_scale, min_interval=0.0)
                if dry_run and step_idx >= 5:
                    break
                continue

            step_mask = blocked_actions.copy()
            if not dry_run:
                self._check_auto_input()
                if not self.read_manual_control()["auto_equip"]:
                    step_mask.update(equip_actions)
            act, val = brain.predict_live_action(step_mask)
            act_label = brain.action_name(act)
            self._last_live_state = st
            self._last_posture = chosen_posture
            if "deploy_cap" not in locked_after_sync:
                self._last_rem_deploy_corrected = st.remaining_deploy
            if step_idx == 0:
                self._last_planned_units = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
            self._save_ai_memory_snapshot(phase=f"采购决策 Step {step_idx + 1}", ui_scale=ui_scale, min_interval=0.0)
            shop_summary = ", ".join(f"#{s}:{c.name}({c.price if c.price is not None else '?'}金)" for s, c in sorted(st.shop_cards.items()))
            promo_badge = " [晋升免费三选一]" if st.in_promo_pick else ""
            _safe_print(
                f"  [Step {step_idx + 1:02d}] R{st.round_num} 钱={st.money} 本={st.level}(升费={st.upgrade_cost}){promo_badge} "
                f"商店=[{shop_summary}] 满手牌={st.hand_full} -> {act_label} (V={val:.2f})"
            )
            cur_shop_names_step = {
                c.name for c in st.shop_cards.values() if (not c.bought) and c.name
            }

            if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                # 晋升免费三选一防白扔兜底：若当前仍处于 0 金晋级选牌（含 OCR 漏扫卡名构造的默认槽位），绝不提前结束采购！
                if st.in_promo_pick and st.shop_cards:
                    promo_unbought = [s_p for s_p, c_p in sorted(st.shop_cards.items()) if not c_p.bought]
                    if promo_unbought:
                        act = ACT_BUY_START + promo_unbought[0]
                        act_label = brain.action_name(act)
                        _safe_print(
                            f"  [晋升兜底拦截] 处于 0 金晋级三选一但模型企图结束休整，改为直接领取卡位#{promo_unbought[0]}！"
                        )
                if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                    # 常规回合锁定「蓝门铁桶死守（blue_turtle）」，首领回合（R14–R15）保持「全员前压（boss_push）」
                    actions_taken.append(act_label)
                    chosen_posture = self._posture_for_round(self._last_turn_round)
                    break

            if not dry_run:
                mc_action = self.read_manual_control()
                if mc_action["paused"]:
                    raise _AutoInputStopped("人工接管，取消当前决策")
                if any(c.get("cmd") == "skip_shop_round" for c in mc_action["pending_commands"]):
                    manual = self.execute_manual_control(context, controller, cfg)
                    if manual.get("clicked_ready") or manual.get("paused"):
                        paused_mid_turn = True
                        break
                    if self._skip_shop_requested:
                        self._skip_shop_requested = False
                        _safe_print("  [手动纠正] 本回合停买，取消尚未发送的操作")
                        break
            skip_shadow_buy_step = False
            if ACT_BUY_START <= act < ACT_BUY_START + 6:
                slot = act - ACT_BUY_START
                card = st.shop_cards.get(slot)
                cname = card.name if card else ""
                # 实机买前资金硬闸门：非晋级免费态下严禁「手里钱 < 真实官价/折后价」盲点买牌，彻底杜绝 2 块钱去买 3 块钱！
                if not st.in_promo_pick and st.money is not None:
                    real_buy_price = 0
                    if 0 <= slot < len(brain.env.shop) and brain.env.shop[slot].name:
                        real_buy_price = int(brain.env._effective_card_price(brain.env.shop[slot]))
                    elif card is not None and card.price is not None and card.price > 0:
                        real_buy_price = int(card.price)
                    if real_buy_price > 0 and int(st.money) < real_buy_price:
                        _safe_print(
                            f"  [资金不足拦截] 实机仅 {st.money} 金 < 卡位#{slot}「{cname or '?'}」真实价格 {real_buy_price} 金，拒绝盲买并同步影子资金！"
                        )
                        if "money" not in locked_after_sync:
                            brain.env.money = max(0, int(st.money))
                        unaffordable_guard_hits += 1
                        if unaffordable_guard_hits >= 2:
                            chosen_posture = self._posture_for_round(self._last_turn_round)
                            break
                        actor._sleep(actor.timings.action_interval_ms)
                        continue
                # 晋升免费三选一但实机手牌已满：若该免费高阶卡无法直接合精锐，先自动卖 1 名整备区最弱过渡干员腾位再拿牌，绝不白扔！
                if st.in_promo_pick and st.hand_full and not dry_run and (card is None or card.kind == "operator"):
                    from env import TWO_MERGE_ELITE_OPS

                    need_m_p = 1 if cname in TWO_MERGE_ELITE_OPS else 2
                    can_merge_p = bool(cname) and brain.env._count_non_elite(cname) >= need_m_p
                    if not can_merge_p:
                        occ_p = self._scan_bench_slots_safe(image, shop_expanded=True, k=ui_scale)
                        if occ_p:
                            occ_p_set = set(occ_p)
                            self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs in occ_p_set]
                            self._prune_bench_summons(occ_p)
                            sellable_p = self._sellable_bench_slots(occ_p)
                            if self.live_bench_summon_slots:
                                dep_s_p, _, _ = self._deploy_bench_summons(
                                    actor,
                                    brain,
                                    safe_fallback_cells=[(1, 2, "right"), (2, 2, "right"), (0, 2, "right"), (1, 1, "right")],
                                    cur_occ=occ_p,
                                    shop_expanded=True,
                                    dry_run=dry_run,
                                    max_summons=1,
                                )
                                if dep_s_p > 0:
                                    _safe_print(f"  [晋升满手牌腾位] 先将待部署区召唤物免费上场，立刻腾出空位领「{cname}」！")
                                    prev_sig = None
                                    stale_count = 0
                                    last_act_was_op_buy = False
                                    allow_promo_overtime = True
                                    actor._sleep(actor.timings.action_interval_ms)
                                    continue
                            if sellable_p:
                                sellable_p_set = set(sellable_p)
                                live_cand_p = [(bs, bn) for bs, bn in self.live_bench_slots if bs in sellable_p_set]
                                focus_fac_p = self._infer_model_focus_faction(model_path)
                                if live_cand_p:
                                    sell_p_slot, sell_p_name = min(
                                        live_cand_p,
                                        key=lambda item: self._unit_deploy_priority(brain, item[1], focus_fac_p),
                                    )
                                else:
                                    sell_p_slot, sell_p_name = sellable_p[-1], ""
                                _safe_print(
                                    f"  [晋升满手牌腾位] 免费三选一「{cname}」遇满手牌，先售出整备#{sell_p_slot}({sell_p_name or '散卡'}) 腾出空位再拿牌！"
                                )
                                actor.sell_bench_unit(
                                    sell_p_slot,
                                    shop_expanded=True,
                                    check_hand_full_fn=(lambda: self.vision.is_hand_full(_capture_frame(), ui_scale)),
                                )
                                self._consume_bench_slot(sell_p_slot)
                                if sell_p_name:
                                    brain.remove_shadow_unit(sell_p_name)
                                prev_sig = None
                                stale_count = 0
                                last_act_was_op_buy = False
                                allow_promo_overtime = True
                                actor._sleep(actor.timings.action_interval_ms)
                                continue
                # 融合 MaaAutoReverse 满手牌防呆与自救：非晋升状态下若满手牌，可立刻合精锐时放行；
                # 否则主动售出 1 名最弱过渡整备卡腾出空位（单回合限 2 次）破除死锁，无法腾位再拦截！
                if not st.in_promo_pick and st.hand_full and (card is None or card.kind == "operator"):
                    from env import TWO_MERGE_ELITE_OPS

                    need_m_f = 1 if cname in TWO_MERGE_ELITE_OPS else 2
                    can_merge_f = bool(cname) and brain.env._count_non_elite(cname) >= need_m_f
                    if not can_merge_f:
                        freed_full_slot = False
                        if (not dry_run) and ("bench" not in locked_after_sync) and auto_free_full_bench_sells < 2:
                            occ_f = self._scan_bench_slots_safe(image, shop_expanded=True, k=ui_scale)
                            if not occ_f:
                                occ_f = [bs for bs, _ in self.live_bench_slots] or list(range(9, -1, -1))
                            self._prune_bench_summons(occ_f)
                            if self.live_bench_summon_slots:
                                dep_s_f, _, _ = self._deploy_bench_summons(
                                    actor,
                                    brain,
                                    safe_fallback_cells=[(1, 2, "right"), (2, 2, "right"), (0, 2, "right"), (1, 1, "right")],
                                    cur_occ=occ_f,
                                    shop_expanded=True,
                                    dry_run=dry_run,
                                    max_summons=1,
                                )
                                if dep_s_f > 0:
                                    _safe_print(
                                        f"  [满手牌自救腾位] 先将待部署区召唤物免费上场，零损失腾出空位拟买「{cname or f'卡位#{slot}'}」！"
                                    )
                                    auto_free_full_bench_sells += 1
                                    prev_sig = None
                                    stale_count = 0
                                    freed_full_slot = True
                            sellable_f = self._sellable_bench_slots(occ_f)
                            if (not freed_full_slot) and sellable_f:
                                sellable_f_set = set(sellable_f)
                                live_cand_f = [(bs, bn) for bs, bn in self.live_bench_slots if bs in sellable_f_set]
                                focus_fac_f = self._infer_model_focus_faction(model_path)
                                if live_cand_f:
                                    weak_f_slot, weak_f_name = min(
                                        live_cand_f,
                                        key=lambda item: self._unit_deploy_priority(brain, item[1], focus_fac_f),
                                    )
                                else:
                                    weak_f_slot, weak_f_name = sellable_f[-1], ""
                                _safe_print(
                                    f"  [满手牌自救腾位] 手牌区满载拟买「{cname or f'卡位#{slot}'}」，先售出整备#{weak_f_slot}({weak_f_name or '散卡'}) 腾空再买！"
                                )
                                actor.sell_bench_unit(
                                    weak_f_slot,
                                    shop_expanded=True,
                                    check_hand_full_fn=(lambda: self.vision.is_hand_full(_capture_frame(), ui_scale)),
                                )
                                self._consume_bench_slot(weak_f_slot)
                                if weak_f_name and hasattr(brain, "remove_shadow_unit"):
                                    brain.remove_shadow_unit(weak_f_name)
                                auto_free_full_bench_sells += 1
                                prev_sig = None
                                stale_count = 0
                                freed_full_slot = True
                        if freed_full_slot:
                            actor._sleep(actor.timings.action_interval_ms)
                            continue
                        full_bench_buy_guard_hits += 1
                        _safe_print(f"  [防呆拦截] 检测到手牌区满载且无法继续自动腾位，跳过盲买卡位#{slot}({cname})")
                        if full_bench_buy_guard_hits >= 2:
                            break
                        actor._sleep(actor.timings.action_interval_ms)
                        continue
                # 装备区 5 格全满防呆：若准备买装备但第 4 行已满 5 件，先尝试自动穿掉 1-2 件腾空，腾不出则跳过盲买！
                occ_eq_before_buy: list[int] | None = None
                if not dry_run and not st.in_promo_pick and card is not None and card.kind == "equipment":
                    if "equip_bag" in locked_after_sync:
                        occ_eq_buy = self._locked_equip_slots()
                    else:
                        occ_eq_buy = self._scan_equip_slots_safe(
                            image,
                            shop_expanded=st.shop_expanded,
                            k=ui_scale,
                            occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                        )
                    occ_eq_before_buy = list(occ_eq_buy)
                    if len(occ_eq_buy) >= 5:
                        freed = self._auto_equip_remaining(
                            context,
                            controller,
                            actor,
                            brain,
                            model_path=model_path,
                            shop_expanded=st.shop_expanded,
                            ui_scale=ui_scale,
                            dry_run=dry_run,
                            max_equips=2,
                        )
                        if freed <= 0:
                            _safe_print(f"  [防呆拦截] 装备区已满 5 格，跳过盲买装备卡位#{slot}({cname})")
                            blocked_actions.add(act)
                            continue
                        occ_eq_before_buy = list(self._last_detected_equip_occ)
                frame_before_buy = image
                actor.buy_shop_card(
                    slot,
                    shop_expanded=(True if st.in_promo_pick else st.shop_expanded),
                    card_name=cname,
                    tap_point=(card.tap_point if card is not None else None),
                )
                self._shop_inspect_cache.pop(slot, None)
                self._shop_inspect_status.pop(slot, None)

                def _card_roi_changed(img_b: Any, img_a: Any) -> bool:
                    try:
                        if img_b is None or img_a is None or getattr(img_b, "size", 0) == 0 or getattr(img_a, "size", 0) == 0:
                            return False
                        hb, wb = img_b.shape[:2]
                        if img_a.shape[:2] != (hb, wb):
                            return False
                        nr = getattr(card, "norm_rect", None) if card is not None else None
                        if isinstance(nr, (list, tuple)) and len(nr) == 4:
                            x1 = max(0, min(wb - 1, int(round(float(nr[0]) * wb))))
                            y1 = max(0, min(hb - 1, int(round(float(nr[1]) * hb))))
                            x2 = max(x1 + 1, min(wb, int(round((float(nr[0]) + float(nr[2])) * wb))))
                            y2 = max(y1 + 1, min(hb, int(round((float(nr[1]) + float(nr[3])) * hb))))
                        elif card is not None and card.tap_point is not None:
                            tx, ty = int(card.tap_point[0]), int(card.tap_point[1])
                            x1, x2 = max(0, tx - 50), min(wb, tx + 50)
                            y1, y2 = max(0, ty - 60), min(hb, ty + 60)
                        else:
                            return False
                        if x2 <= x1 or y2 <= y1:
                            return False
                        diff_m = float(np.mean(np.abs(img_a[y1:y2, x1:x2].astype(np.float32) - img_b[y1:y2, x1:x2].astype(np.float32))))
                        return diff_m >= 8.0
                    except Exception:
                        return False

                # 实机买完干员后先核验确实成交（整备变化 / 资金扣减 / 免费卡面消失），确认成交后再合精锐与记账，严防满手牌弹窗遮挡卡面骗过 ROI 差分导致无限空买与虚空合精锐！
                if not dry_run and (card is None or card.kind == "operator"):
                    frame_after_buy = _capture_frame()
                    located = self.vision.find_hand_change_slot(frame_before_buy, frame_after_buy, k=ui_scale)
                    has_visual_pair = bool(
                        frame_before_buy is not None
                        and frame_after_buy is not None
                        and getattr(frame_before_buy, "size", 0) > 0
                        and getattr(frame_after_buy, "size", 0) > 0
                        and (int(frame_before_buy.max()) - int(frame_before_buy.min())) >= 8
                        and (int(frame_after_buy.max()) - int(frame_after_buy.min())) >= 8
                    )
                    is_paid_op_buy = bool(
                        (not st.in_promo_pick)
                        and not (card is not None and card.price is not None and int(card.price) == 0)
                    )
                    m_after_op: int | None = None
                    if is_paid_op_buy and st.money is not None and hasattr(self.vision, "read_money"):
                        m_after_op = self.vision.read_money(context, frame_after_buy, k=ui_scale)
                    money_dropped = bool(m_after_op is not None and st.money is not None and m_after_op < int(st.money))
                    money_unchanged_paid = bool(
                        is_paid_op_buy and st.money is not None and m_after_op is not None and m_after_op >= int(st.money)
                    )
                    buy_confirmed = True
                    if has_visual_pair and located is None:
                        card_changed = _card_roi_changed(frame_before_buy, frame_after_buy)
                        if money_unchanged_paid:
                            # 铁律：常规付费卡点击后实机一分未扣且整备无新增，哪怕弹窗/详情栏遮住了卡面（card_changed=True）也绝不算成交！
                            buy_confirmed = False
                        elif (not card_changed) and (not money_dropped):
                            buy_confirmed = False
                    if not buy_confirmed:
                        skip_shadow_buy_step = True
                        toast_full = bool(
                            self.vision.is_hand_full(frame_after_buy, ui_scale)
                            or (
                                hasattr(self.vision, "is_bench_full_toast")
                                and self.vision.is_bench_full_toast(context, frame_after_buy)
                            )
                        )
                        if hasattr(self.vision, "has_detail_panel") and self.vision.has_detail_panel(frame_after_buy):
                            if hasattr(actor, "dismiss_detail_safe"):
                                actor.dismiss_detail_safe(
                                    self.occupied_board_cells,
                                    self.geo,
                                    shop_expanded=bool(st.shop_expanded),
                                )
                            else:
                                actor.dismiss_detail()
                        if toast_full:
                            st.hand_full = True
                            _safe_print(
                                f"  [买卡未生效·整备区已满] 卡位#{slot}「{cname or '?'}」未扣钱且命中满手牌提示，取消记账并触发腾位自救！"
                            )
                            if ("bench" not in locked_after_sync) and auto_free_full_bench_sells < 2:
                                occ_fb = self._scan_bench_slots_safe(frame_before_buy, shop_expanded=True, k=ui_scale)
                                if not occ_fb:
                                    occ_fb = [bs for bs, _ in self.live_bench_slots] or list(range(9, -1, -1))
                                self._prune_bench_summons(occ_fb)
                                freed_fb_by_summon = False
                                if self.live_bench_summon_slots:
                                    dep_s_fb, _, _ = self._deploy_bench_summons(
                                        actor,
                                        brain,
                                        safe_fallback_cells=[(1, 2, "right"), (2, 2, "right"), (0, 2, "right"), (1, 1, "right")],
                                        cur_occ=occ_fb,
                                        shop_expanded=True,
                                        dry_run=dry_run,
                                        max_summons=1,
                                    )
                                    if dep_s_fb > 0:
                                        _safe_print("    -> [满手牌自救] 先将待部署区召唤物免费部署上场，零损失破除满手牌死锁！")
                                        auto_free_full_bench_sells += 1
                                        prev_sig = None
                                        stale_count = 0
                                        freed_fb_by_summon = True
                                sellable_fb = self._sellable_bench_slots(occ_fb)
                                if (not freed_fb_by_summon) and sellable_fb:
                                    sellable_fb_set = set(sellable_fb)
                                    live_cand_fb = [(bs, bn) for bs, bn in self.live_bench_slots if bs in sellable_fb_set]
                                    focus_fac_fb = self._infer_model_focus_faction(model_path)
                                    if live_cand_fb:
                                        w_slot, w_name = min(
                                            live_cand_fb,
                                            key=lambda item: self._unit_deploy_priority(brain, item[1], focus_fac_fb),
                                        )
                                    else:
                                        w_slot, w_name = sellable_fb[-1], ""
                                    _safe_print(
                                        f"    -> [满手牌自救] 主动售出整备#{w_slot}({w_name or '散卡'}) 打破满手牌死锁！"
                                    )
                                    actor.sell_bench_unit(
                                        w_slot,
                                        shop_expanded=True,
                                        check_hand_full_fn=(lambda: self.vision.is_hand_full(_capture_frame(), ui_scale)),
                                    )
                                    self._consume_bench_slot(w_slot)
                                    if w_name and hasattr(brain, "remove_shadow_unit"):
                                        brain.remove_shadow_unit(w_name)
                                    auto_free_full_bench_sells += 1
                                    prev_sig = None
                                    stale_count = 0
                        else:
                            _safe_print(
                                f"  [买卡未生效] 卡位#{slot}「{cname or '?'}」点击后资金未扣且整备区无新增，取消记账与影子入队防幻觉！"
                            )
                    else:
                        unaffordable_guard_hits = 0
                        full_bench_buy_guard_hits = 0
                        merged_now = bool(cname) and self._reconcile_operator_merge_on_buy(cname)
                        if not merged_now and located is not None:
                            b_slot, _ = located
                            self.live_bench_slots = [x for x in self.live_bench_slots if x[0] != b_slot]
                            self.live_bench_slots.append((b_slot, cname))
                            self.live_bench_meta[b_slot] = {
                                "name": cname,
                                "elite": False,
                                "equips": [],
                                "confidence": 1.0,
                                "uncertain": False,
                                "inspect_status": "none",
                                "source": "buy",
                            }
                elif (
                    not dry_run
                    and card is not None
                    and card.kind == "equipment"
                    and cname
                    and "equip_bag" not in locked_after_sync
                ):
                    frame_after_eq = _capture_frame()
                    try:
                        occ_eq_after = self._scan_equip_slots_safe(
                            frame_after_eq,
                            shop_expanded=st.shop_expanded,
                            k=ui_scale,
                            occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                        )
                    except Exception:
                        occ_eq_after = list(self._last_detected_equip_occ)
                    eq_before_list = occ_eq_before_buy if occ_eq_before_buy is not None else self._last_detected_equip_occ
                    has_visual_eq = bool(
                        frame_before_buy is not None
                        and frame_after_eq is not None
                        and getattr(frame_before_buy, "size", 0) > 0
                        and getattr(frame_after_eq, "size", 0) > 0
                        and (int(frame_before_buy.max()) - int(frame_before_buy.min())) >= 8
                        and (int(frame_after_eq.max()) - int(frame_after_eq.min())) >= 8
                    )
                    eq_confirmed = True
                    if has_visual_eq and list(occ_eq_after) == list(eq_before_list):
                        card_changed_eq = _card_roi_changed(frame_before_buy, frame_after_eq)
                        is_paid_eq = bool(
                            (not st.in_promo_pick)
                            and not (card.price is not None and int(card.price) == 0)
                        )
                        m_after_eq: int | None = None
                        if is_paid_eq and st.money is not None and hasattr(self.vision, "read_money"):
                            m_after_eq = self.vision.read_money(context, frame_after_eq, k=ui_scale)
                        money_dropped_eq = bool(m_after_eq is not None and st.money is not None and m_after_eq < int(st.money))
                        money_unchanged_eq = bool(
                            is_paid_eq and st.money is not None and m_after_eq is not None and m_after_eq >= int(st.money)
                        )
                        if money_unchanged_eq or ((not card_changed_eq) and (not money_dropped_eq)):
                            eq_confirmed = False
                    if not eq_confirmed:
                        skip_shadow_buy_step = True
                        if hasattr(self.vision, "has_detail_panel") and self.vision.has_detail_panel(frame_after_eq):
                            if hasattr(actor, "dismiss_detail_safe"):
                                actor.dismiss_detail_safe(
                                    self.occupied_board_cells,
                                    self.geo,
                                    shop_expanded=bool(st.shop_expanded),
                                )
                            else:
                                actor.dismiss_detail()
                        _safe_print(
                            f"  [买装备未生效] 卡位#{slot}「{cname}」点击后资金未扣且装备区无新增，取消记账与影子入队防幻觉！"
                        )
                    else:
                        unaffordable_guard_hits = 0
                        self._record_bought_equipment(
                            cname,
                            eq_before_list,
                            occ_eq_after,
                            brain=brain,
                        )
            elif act == ACT_UPGRADE:
                actor.upgrade_shop(
                    shop_expanded=st.shop_expanded,
                    upgrade_center=st.upgrade_button_center,
                    already_pending=st.upgrade_pending,
                )
                if not dry_run:
                    upgrade_check = {"level": st.level, "money": st.money, "waits": 0, "spent": False, "unchanged": 0}
            elif act == ACT_REFRESH:
                actor.refresh_shop(shop_expanded=st.shop_expanded)
                self._shop_inspect_cache.clear()
                self._shop_inspect_status.clear()
                self._inspected_shop_sig = None
                self._override_locked_fields.discard("shop")
            elif act == ACT_FREEZE:
                actor.toggle_freeze(shop_expanded=st.shop_expanded)
            elif ACT_SELL_START <= act < ACT_SELL_START + 10:
                sell_idx = act - ACT_SELL_START
                target_sell_name = (
                    brain.env.bench[sell_idx].spec.name
                    if 0 <= sell_idx < len(brain.env.bench)
                    else ""
                )
                occ_now: list[int] = []
                bench_locked = "bench" in locked_after_sync
                if bench_locked:
                    occ_now = self._locked_bench_slots()
                    if not occ_now:
                        _safe_print("  [跳过无效卖牌] 已锁定整备区为空，跳过空拖卖人")
                        blocked_actions.update(bench_sales)
                        continue
                elif not dry_run and st.shop_expanded:
                    occ_now = self._scan_bench_slots_safe(image, shop_expanded=True, k=ui_scale)
                    if not occ_now:
                        if st.hand_full or self.vision.is_hand_full(image, ui_scale):
                            # 极端高纹理/遮罩下若满手牌警示已亮起，绝不因空扫锁死卖牌！
                            occ_now = [bs for bs, _ in self.live_bench_slots] or list(range(9, -1, -1))
                            _safe_print(
                                f"  [满手牌卖牌兜底] 满手牌警示已亮但视觉未检出整备槽，回退槽位 {occ_now[:4]} 执行售出破除死锁！"
                            )
                        else:
                            _safe_print("  [跳过无效卖牌] 视觉扫描整备区为空，跳过空拖卖人")
                            blocked_actions.update(bench_sales)
                            continue
                    else:
                        occ_set = set(occ_now)
                        self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs in occ_set]
                        self._prune_bench_summons(occ_now)
                        for bs_rm in list(self.live_bench_meta.keys()):
                            if bs_rm not in occ_set:
                                self.live_bench_meta.pop(bs_rm, None)
                    # 过滤待部署区召唤物槽位（召唤物不可售出换钱，绝不空拖卖召唤物！）
                    sellable_occ = self._sellable_bench_slots(occ_now)
                    if not sellable_occ:
                        _safe_print("  [跳过无效卖牌] 待部署区当前仅剩召唤物（不可售出），跳过空拖卖牌")
                        blocked_actions.update(bench_sales)
                        continue
                    occ_now = sellable_occ

                matched_pos: int | None = None
                if target_sell_name:
                    for pos_i, (bs_chk, bn) in enumerate(self.live_bench_slots):
                        if bn == target_sell_name and not self._is_summon_bench_slot(bs_chk):
                            matched_pos = pos_i
                            break
                if matched_pos is not None:
                    real_slot = self.live_bench_slots[matched_pos][0]
                    if occ_now and real_slot not in occ_now and not bench_locked:
                        _safe_print(f"  [跳过无效卖牌] 未确认「{target_sell_name}」的实际位置，保留原卡")
                        blocked_actions.add(act)
                        continue
                    sell_idx = real_slot
                elif target_sell_name == "伊桑" or (target_sell_name and self.live_bench_slots):
                    prefix = "[伊桑安全跳过]" if target_sell_name == "伊桑" else "[跳过无效卖牌]"
                    _safe_print(f"  {prefix} 未确认「{target_sell_name}」位置，避免误卖其他干员")
                    blocked_actions.add(act)
                    continue
                elif occ_now:
                    # 匿名兜底卖槽前：若场上有召唤者干员且允许点击查名，抽检目标槽确认非召唤物再卖！
                    chosen_anon = occ_now[-1]
                    has_summon_owner = bool(
                        hasattr(self.vision, "summon_owner_ops")
                        and any(nm in self.vision.summon_owner_ops for nm in self.board_unit_records.values())
                    )
                    if (
                        (not dry_run)
                        and (not bench_locked)
                        and has_summon_owner
                        and self.read_manual_control().get("click_inspect_uncertain", True)
                        and (
                            context is not None
                            or getattr(self.vision, "_custom_ocr_fn", None) is not None
                            or "inspect_point_via_detail" in self.__dict__
                        )
                    ):
                        found_non_summon: int | None = None
                        for cand_s in reversed(occ_now):
                            b_pt_s = self.geo.bench_slot_point(cand_s, actor.w, actor.h, shop_expanded=True, k=ui_scale)
                            rd_s = self.inspect_point_via_detail(
                                context,
                                controller,
                                actor,
                                b_pt_s,
                                expected_kind="operator",
                                before_image=image,
                                shop_expanded=True,
                                label=f"卖前验槽#{cand_s}",
                            )
                            if rd_s.kind == "summon":
                                self._record_bench_summon(cand_s, rd_s.name or "召唤物", confidence=float(rd_s.confidence))
                                _safe_print(f"  [卖前拦截·召唤物] 整备格#{cand_s} 为召唤物「{rd_s.name or '召唤物'}」（不可出售），跳过改选下一格")
                                continue
                            found_non_summon = cand_s
                            break
                        if found_non_summon is None:
                            _safe_print("  [跳过无效卖牌] 待部署区待卖匿名槽经查均为召唤物（不可出售），跳过空拖卖牌")
                            blocked_actions.update(bench_sales)
                            continue
                        chosen_anon = found_non_summon
                    sell_idx = chosen_anon  # 优先卖最左侧较早购入的低费凑数干员

                if occ_now and sell_idx not in occ_now and not bench_locked:
                    sell_idx = occ_now[-1]
                actor.sell_bench_unit(
                    sell_idx,
                    shop_expanded=st.shop_expanded,
                    check_hand_full_fn=(None if dry_run else (lambda: self.vision.is_hand_full(_capture_frame(), ui_scale))),
                )
                self._consume_bench_slot(sell_idx)
                if target_sell_name == "伊桑":
                    _safe_print(f"  [伊桑即买即卖] 已售出整备位#{sell_idx}「伊桑」，下步自动重扫随机抽到的体系干员！")
            elif act in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
                # 尊重手动开关 auto_equip；开启时视觉现扫第 4 行 5 格装备区并优先穿给主人指定/场上真实主力
                mc_eq = self.read_manual_control()
                if not mc_eq["auto_equip"] and not dry_run:
                    _safe_print("  [手动纠正] 已关闭自动穿装备，跳过本步穿装留给主人手穿")
                    blocked_actions.add(act)
                    continue
                equip_locked_step = "equip_bag" in locked_after_sync
                eq_slot_to_use: int | None = None
                if equip_locked_step:
                    occ_eq = self._locked_equip_slots()
                    self._last_detected_equip_occ = list(occ_eq)
                    if occ_eq:
                        eq_slot_to_use = self._pick_locked_equip_slot(
                            brain,
                            occ_eq,
                            to_tank=(act == ACT_EQUIP_TANK),
                        )
                    else:
                        blocked_actions.update(equip_actions)
                        _safe_print("  [跳过无效穿装] 已锁定装备区为空，跳过空拖")
                        actor._sleep(actor.timings.action_interval_ms)
                        continue
                elif dry_run:
                    eq_slot_to_use = 0
                else:
                    occ_eq = self._scan_equip_slots_safe(
                        image,
                        shop_expanded=st.shop_expanded,
                        k=ui_scale,
                        occupied_bench_slots=self._last_detected_bench_occ or [s for s, _ in self.live_bench_slots],
                    )
                    self._last_detected_equip_occ = list(occ_eq)
                    valid_eq = [
                        s for s in occ_eq
                        if not (
                            self._inspected_equip_cache.get(s) is not None
                            and self._inspected_equip_cache[s].kind == "operator"
                        )
                    ]
                    if valid_eq:
                        eq_slot_to_use = valid_eq[0]  # 从右往左优先穿高阶装备
                    else:
                        _safe_print("  [跳过无效穿装] 第 4 行装备区未检测到有效装备，跳过空拖")
                if eq_slot_to_use is None:
                    blocked_actions.update(equip_actions)
                    continue
                skip_shadow_equip_step = False
                if eq_slot_to_use is not None:
                    eq_name_step: str | None = None
                    eq_elite_step = False
                    if not dry_run:
                        eq_cached = self._inspected_equip_cache.get(eq_slot_to_use)
                        if eq_cached is None and mc_eq.get("click_inspect_uncertain", True) and context is not None:
                            eq_pt_step = self.geo.equip_slot_point(
                                eq_slot_to_use,
                                actor.w,
                                actor.h,
                                shop_expanded=st.shop_expanded,
                            )
                            eq_cached = self.inspect_point_via_detail(
                                context,
                                controller,
                                actor,
                                eq_pt_step,
                                expected_kind="equipment",
                                before_image=image,
                                shop_expanded=st.shop_expanded,
                                label=f"装备格#{eq_slot_to_use}",
                            )
                            self._inspected_equip_cache[eq_slot_to_use] = eq_cached
                            self._equip_inspect_status[eq_slot_to_use] = "confirmed" if eq_cached.name else "failed"
                        if eq_cached is not None and eq_cached.kind == "operator":
                            _safe_print(f"  [装备区误判] 装备格#{eq_slot_to_use} 详情为干员「{eq_cached.name or '未知'}」，跳过该格")
                            self._dump_equip_calib(image, st.shop_expanded)
                            blocked_actions.add(act)
                            continue
                        if eq_cached is not None and eq_cached.name:
                            eq_name_step = eq_cached.name
                            eq_elite_step = bool(eq_cached.elite == 1)
                    elif equip_locked_step:
                        eq_cached_dry = self._inspected_equip_cache.get(eq_slot_to_use)
                        if eq_cached_dry is not None and eq_cached_dry.name:
                            eq_name_step = eq_cached_dry.name
                            eq_elite_step = bool(eq_cached_dry.elite == 1)
                    elif brain.env.equip_bag:
                        eq_name_step = self._equip_inst_name(brain.env.equip_bag[0]) or None
                    tgt_cell: tuple[int, int] | None = None
                    focus_fac_now = self._infer_model_focus_faction(model_path)
                    pending_step_names = tuple(
                        nm
                        for nm in (self._equip_inst_name(eq_b) for eq_b in brain.env.equip_bag)
                        if nm and nm != eq_name_step
                    )
                    full_eq_cells = {
                        c for c, m in self.board_unit_meta.items() if len(m.get("equips") or ()) >= 2
                    }
                    ordered_targets = self._select_equip_targets(
                        brain,
                        focus_fac_now,
                        prefer_tank=(act == ACT_EQUIP_TANK),
                        priority_ops=mc_eq.get("equip_priority_ops") or [],
                        exclude_cells=full_eq_cells,
                        equip_name=eq_name_step,
                        pending_equip_names=pending_step_names,
                    )
                    if ordered_targets:
                        tgt_cell = ordered_targets[0][0]
                    elif dry_run and not self.board_unit_records:
                        plan = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
                        if plan:
                            p_t = plan[0] if act == ACT_EQUIP_TANK else plan[-1]
                            cand_cell = (p_t.col, p_t.row)
                            if cand_cell not in full_eq_cells:
                                tgt_cell = cand_cell
                    if tgt_cell is not None:
                        tgt_unit_nm = self.board_unit_records.get(tgt_cell, "主力")
                        step_cov = self.resolve_transform_covenant(brain, eq_name_step)
                        tgt_worn_now = self._unit_worn_items(brain, tgt_unit_nm)
                        is_real_iso = bool(
                            step_cov and (ISOMORPH_EQUIP_NAME in tgt_worn_now or ISOMORPH_EQUIP_NAME in pending_step_names)
                        )
                        _safe_print(
                            f"  [实机穿装] {eq_name_step or f'装备格#{eq_slot_to_use}'} -> 棋盘{tgt_cell} ({tgt_unit_nm})"
                            + (f" [同构体转职→{step_cov}]" if is_real_iso else "")
                        )
                        if not dry_run and not self.read_manual_control()["auto_equip"]:
                            continue
                        actor.equip_to_board_cell(eq_slot_to_use, tgt_cell[0], tgt_cell[1], shop_expanded=st.shop_expanded)
                        if not dry_run:
                            prev_tgt_meta = dict(self.board_unit_meta.get(tgt_cell) or {})
                            prev_tgt_len = len(prev_tgt_meta.get("equips") or ())
                            prev_tgt_elite = prev_tgt_meta.get("elite")
                            has_real_tgt = tgt_unit_nm in self.board_unit_records.values()
                            if has_real_tgt:
                                self._record_cell_equipped(tgt_cell, tgt_unit_nm, eq_name_step, elite=eq_elite_step)
                            self._consume_equipped_slot(eq_slot_to_use)
                            if equip_locked_step or (eq_name_step and has_real_tgt):
                                skip_shadow_equip_step = self._sync_shadow_equip_to_board(
                                    brain,
                                    equip_name=eq_name_step,
                                    equip_elite=eq_elite_step,
                                    target_name=tgt_unit_nm,
                                    target_elite=prev_tgt_elite,
                                    prev_equip_count=prev_tgt_len,
                                    force_skip_shadow=equip_locked_step,
                                )
                    else:
                        _safe_print(
                            f"  [跳过无效穿装] 场上暂无可穿装备空位（全员已满 2 件或空场），保留装备格#{eq_slot_to_use}"
                        )
                        blocked_actions.update(equip_actions)
                        actor._sleep(actor.timings.action_interval_ms)
                        continue
            elif act == ACT_SELL_EQUIP:
                _safe_print("  [跳过卖装备] 目前没有可确认的卖装备操作，保留原装备")
                continue

            if not skip_shadow_buy_step:
                if (dry_run or act != ACT_UPGRADE) and not (act in equip_actions and skip_shadow_equip_step):
                    brain.apply_shadow_action(act)
                actions_taken.append(act_label)
                if not dry_run:
                    _safe_print(f"  [已发送] {act_label}")
                if ACT_BUY_START <= act < ACT_BUY_START + 6:
                    # 新买入可能填回原来的空整备格和装备格。
                    blocked_actions.difference_update(bench_sales | equip_actions)
                elif act == ACT_REFRESH:
                    blocked_actions.difference_update(range(ACT_BUY_START, ACT_BUY_START + 6))
            if (
                (ACT_BUY_START <= act < ACT_BUY_START + 6)
                or (ACT_SELL_START <= act < ACT_SELL_START + 10)
                or act in (ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP)
            ):
                self._last_planned_units = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
                self._save_ai_memory_snapshot(phase=f"{'未确认' if skip_shadow_buy_step else '模拟' if dry_run else '已发送'}:{act_label}", ui_scale=ui_scale, min_interval=0.0)
            prev_shop_names = cur_shop_names_step
            last_act_was_op_buy = bool(
                (not skip_shadow_buy_step)
                and ACT_BUY_START <= act < ACT_BUY_START + 6
                and (st.shop_cards.get(act - ACT_BUY_START) is None or st.shop_cards[act - ACT_BUY_START].kind == "operator")
            )
            if last_act_was_op_buy:
                allow_promo_overtime = True
            actor._sleep(actor.timings.action_interval_ms)
            if dry_run and step_idx >= 5:
                break

        # 休整采购结束后，仅当本回合确实处于未就绪休整期且未被人工暂停时，执行部署 + 换人 + Phase C 自动穿装 + 准备就绪！
        if (
            not paused_mid_turn
            and entered_valid_rest
            and actor is not None
            and last_state is not None
            and last_state.is_rest_phase
            and not last_state.is_ready
            and _still_in_rest()
        ):
            st = last_state
            locked_deploy = set(getattr(brain, "_override_locked_fields", ()) or ()) | set(self._override_locked_fields)
            bench_locked_deploy = "bench" in locked_deploy
            planned = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
            focus_fac = routed_faction or self._infer_model_focus_faction(model_path)
            # 全 10 张官方地图高频通用安全通道格（当目标格因随机地图高台/占位弹回时自动换格重试）
            safe_fallback_cells = [
                (1, 2, "right"),
                (2, 2, "right"),
                (3, 2, "right"),
                (1, 3, "right"),
                (2, 3, "right"),
                (3, 3, "right"),
                (4, 2, "right"),
                (2, 1, "right"),
                (3, 1, "right"),
                (4, 1, "right"),
                (4, 3, "right"),
                (1, 1, "right"),
                (2, 0, "right"),
                (3, 0, "right"),
            ]

            # 1) 现场视觉扫描展开态整备区真正站着干员的槽位（"bench" 锁定时直接使用锁定整备槽位）
            live_occupied: list[int] = []
            cur_shop_expanded = st.shop_expanded
            if bench_locked_deploy:
                live_occupied = self._locked_bench_slots()
            elif not dry_run and cur_shop_expanded:
                cur_frame = _capture_frame()
                self._save_live_preview(cur_frame, min_interval=0.0)
                live_occupied = self._scan_bench_slots_safe(cur_frame, shop_expanded=True, k=ui_scale)
                # 剔除已经消失（合并/已售/已上场）的过期整备格记录（"bench" 被 override 锁定时不冲刷）
                if live_occupied:
                    occ_set = set(live_occupied)
                    self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs in occ_set]
                    self._prune_bench_summons(live_occupied)
                    for bs_rm in list(self.live_bench_meta.keys()):
                        if bs_rm not in occ_set:
                            self.live_bench_meta.pop(bs_rm, None)
                    # 对整备区里视觉可见但不知姓名的干员，单击详情栏查清名字/精锐状态（若为召唤物则立刻隔离至召唤物表！）
                    mc_dep = self.read_manual_control()
                    if mc_dep.get("click_inspect_uncertain", True):
                        known_bench = {bs for bs, bn in self.live_bench_slots if bn} | set(self.live_bench_summon_slots.keys())
                        unknown_slots = [s for s in live_occupied if s not in known_bench]
                        for unk_s in unknown_slots:
                            b_pt = self.geo.bench_slot_point(unk_s, actor.w, actor.h, shop_expanded=True, k=ui_scale)
                            rd_op = self.inspect_point_via_detail(
                                context,
                                controller,
                                actor,
                                b_pt,
                                expected_kind="operator",
                                before_image=cur_frame,
                                shop_expanded=True,
                                label=f"整备格#{unk_s}",
                            )
                            if rd_op.kind == "summon":
                                self._record_bench_summon(unk_s, rd_op.name or "召唤物", confidence=float(rd_op.confidence))
                                _safe_print(
                                    f"  [详情查名·召唤物] 整备格#{unk_s} -> 「{rd_op.name or '召唤物'}」（不可售出，将免费独立部署）"
                                )
                            elif rd_op.name and rd_op.kind == "operator":
                                self.live_bench_summon_slots.pop(unk_s, None)
                                self.live_bench_slots = [x for x in self.live_bench_slots if x[0] != unk_s]
                                self.live_bench_slots.append((unk_s, rd_op.name))
                                self.live_bench_meta[unk_s] = {
                                    "name": rd_op.name,
                                    "elite": (bool(rd_op.elite == 1) if rd_op.elite is not None else None),
                                    "equips": list(rd_op.equips or []),
                                    "confidence": round(float(rd_op.confidence), 4),
                                    "uncertain": False,
                                    "inspect_status": "confirmed",
                                    "source": "detail_panel",
                                }
                            else:
                                self.live_bench_meta[unk_s] = {
                                    "name": "",
                                    "elite": None,
                                    "equips": [],
                                    "confidence": round(float(rd_op.confidence), 4),
                                    "uncertain": True,
                                    "inspect_status": "failed",
                                    "source": "detail_panel",
                                }

            # 辅助函数：按槽位号反查干员名（优先精确追踪名，兜底影子环境尚未上场的干员名）
            def _slot_unit_name(slot_idx: int, fallback_idx: int = 0) -> str:
                for bs, bn in reversed(self.live_bench_slots):
                    if bs == slot_idx and bn:
                        return bn
                deployed_names = list(self.board_unit_records.values())
                unplaced_planned = [pu.unit.name for pu in planned if pu.unit.name not in deployed_names]
                if 0 <= fallback_idx < len(unplaced_planned):
                    return unplaced_planned[fallback_idx]
                if 0 <= fallback_idx < len(planned):
                    return planned[fallback_idx].unit.name
                return ""

            # 辅助函数：确保商店展开并重扫整备区占用槽位
            def _ensure_expanded_and_scan(
                last_deploy: tuple[int, int, str] | None = None,
            ) -> tuple[bool, list[int] | None]:
                nonlocal cur_shop_expanded
                if dry_run:
                    return cur_shop_expanded, list(live_occupied)
                chk = _capture_frame()
                if self.vision.is_sell_overlay_visible(context, chk):
                    if last_deploy is not None:
                        lc, lr, lf = last_deploy
                        _p0, aim_pt = self.geo.facing_aim_segment(lc, lr, lf, actor.w, actor.h)
                        _safe_print(f"    [朝向补滑] 检测到仍停留在选朝向态（拖拽至此售出/详情遮罩），原地补滑朝向 {lf}...")
                        actor.aim_on_tile(
                            _p0,
                            aim_pt,
                            hold_start_ms=80,
                            move_ms=260,
                            hold_end_ms=100,
                            steps=8,
                            label=f"补滑({lc},{lr})朝向{lf}",
                        )
                        actor._sleep(280)
                        chk = _capture_frame()
                    if self.vision.is_sell_overlay_visible(context, chk):
                        _safe_print("    [脱困复位] 仍停留在选朝向/售出遮罩，点空白格安全取消以免卡死！")
                        if hasattr(actor, "dismiss_detail_safe"):
                            actor.dismiss_detail_safe(self.occupied_board_cells, self.geo, shop_expanded=bool(cur_shop_expanded))
                        else:
                            actor.dismiss_detail()
                        actor._sleep(220)
                        chk = _capture_frame()
                exp = self.vision.is_shop_expanded(context, chk, ui_scale)
                if not exp:
                    actor.ensure_shop_open(False)
                    actor._sleep(300)
                    chk = _capture_frame()
                    exp = self.vision.is_shop_expanded(context, chk, ui_scale)
                    if not exp:
                        # 再静等一次展开动画落稳，绝不二次误点把刚展开的商店点关！
                        actor._sleep(280)
                        chk = _capture_frame()
                        exp = self.vision.is_shop_expanded(context, chk, ui_scale)
                cur_shop_expanded = exp
                self._save_live_preview(chk, min_interval=0.0)
                if not exp:
                    return False, None
                if bench_locked_deploy:
                    return True, self._locked_bench_slots()
                return True, self._scan_bench_slots_safe(chk, shop_expanded=True, k=ui_scale)

            used_cells: set[tuple[int, int]] = set(self.occupied_board_cells) | set(self.summon_board_cells.keys())
            skipped_bench_slots: set[int] = set()
            cur_occ = list(live_occupied)
            if "deploy_cap" in locked_deploy and self._last_rem_deploy_corrected is not None:
                rem_deploy_now: int | None = int(self._last_rem_deploy_corrected)
            else:
                rem_deploy_now = st.remaining_deploy
            # 反 OCR「0 误识为 8」纠偏：中后期场上已落位 ≥ 5 人时，剩余部署数不可能跳回 8（空心数字 0 极易被读成 8）
            if rem_deploy_now == 8 and len(self.occupied_board_cells) >= 5:
                corrected_rem = 0 if len(self.occupied_board_cells) >= 7 else max(0, 8 - len(self.occupied_board_cells))
                _safe_print(
                    f"  [OCR 纠偏] 场上已站 {len(self.occupied_board_cells)} 人却读出剩余可放=8（疑似 0 误识为 8），已纠偏为 {corrected_rem}"
                )
                rem_deploy_now = corrected_rem

            self._last_planned_units = planned
            if not bench_locked_deploy:
                self._last_detected_bench_occ = list(live_occupied) if live_occupied else list(self._last_detected_bench_occ)
            self._last_rem_deploy_corrected = rem_deploy_now
            self._last_posture = chosen_posture
            self._save_ai_memory_snapshot(phase="准备部署", ui_scale=ui_scale, min_interval=0.0)

            # ── 阶段 A：尚有空部署位（remaining_deploy > 0 或未知）时，优先把整备区高优先级干员按近/远程精准拖上场 ──
            if (
                (live_occupied or self.live_bench_slots or (planned and not bench_locked_deploy))
                and (rem_deploy_now is None or rem_deploy_now > 0)
            ):
                deploy_limit = (
                    rem_deploy_now
                    if rem_deploy_now is not None
                    else max(
                        len(live_occupied),
                        len(self.live_bench_slots),
                        0 if bench_locked_deploy else min(4, len(planned)),
                    )
                )
                # 融合整备区槽位（严格过滤召唤物槽位，绝不把召唤物错当真干员占部署配额），按干员战力/专精优先级降序排列
                raw_slots: list[int] = []
                for s_idx, bn in reversed(self.live_bench_slots):
                    if (not self._is_summon_bench_slot(s_idx)) and (not bench_locked_deploy or bn) and s_idx not in raw_slots:
                        raw_slots.append(s_idx)
                for s_idx in live_occupied:
                    if (not self._is_summon_bench_slot(s_idx)) and s_idx not in raw_slots:
                        raw_slots.append(s_idx)
                if not bench_locked_deploy:
                    for fallback_i in range(9, -1, -1):
                        if len(raw_slots) >= deploy_limit:
                            break
                        if (not self._is_summon_bench_slot(fallback_i)) and fallback_i not in raw_slots:
                            raw_slots.append(fallback_i)

                need_heal_now = not self._board_has_healer(brain)
                deploy_slots = sorted(
                    raw_slots,
                    key=lambda s: (self._unit_deploy_priority(brain, _slot_unit_name(s), focus_fac, need_healer=need_heal_now), s),
                    reverse=True,
                )

                non_summon_occ = [s for s in live_occupied if not self._is_summon_bench_slot(s)]
                target_count = (
                    len(raw_slots)
                    if bench_locked_deploy
                    else max(len(planned), len(non_summon_occ), len(self.live_bench_slots))
                )
                n_deploy = min(deploy_limit, target_count, len(deploy_slots))
                if not dry_run and live_occupied:
                    n_deploy = min(n_deploy, max(len(non_summon_occ), len(self.live_bench_slots)))
                _safe_print(
                    f"  [部署阶段] 阵型={chosen_posture} | 剩余可放={rem_deploy_now} | "
                    f"现扫有干员格={non_summon_occ} | 召唤物格={sorted(self.live_bench_summon_slots.keys())} | 拟部署槽位={deploy_slots[:n_deploy]}"
                )
                for idx_d in range(n_deploy):
                    real_bench_idx: int | None = None
                    if not dry_run and (idx_d > 0 or not cur_shop_expanded):
                        cur_shop_expanded, scanned_occ = _ensure_expanded_and_scan()
                        if scanned_occ is not None:
                            cur_occ = scanned_occ
                        available_occ = [
                            s for s in cur_occ
                            if s not in skipped_bench_slots and not self._is_summon_bench_slot(s)
                        ]
                        if not available_occ:
                            _safe_print(f"  [部署结束] 整备区已无更多可上场干员（已跳过受阻格={sorted(skipped_bench_slots)}）")
                            break
                        need_heal_step = not self._board_has_healer(brain)
                        available_occ.sort(
                            key=lambda s: (self._unit_deploy_priority(brain, _slot_unit_name(s, idx_d), focus_fac, need_healer=need_heal_step), s),
                            reverse=True,
                        )
                        real_bench_idx = available_occ[0]
                    else:
                        for cand_slot in deploy_slots[idx_d:]:
                            if cand_slot not in skipped_bench_slots and not self._is_summon_bench_slot(cand_slot):
                                real_bench_idx = cand_slot
                                break
                        if real_bench_idx is None:
                            break

                    unit_name = _slot_unit_name(real_bench_idx, idx_d)
                    unit_label = unit_name or f"整备干员#{idx_d + 1}"
                    unit_spec_dep = brain.env.catalog.operators.get(unit_name)
                    unit_is_melee = unit_spec_dep.is_melee if unit_spec_dep is not None else None
                    blocked_for_unit = (
                        self._match_blocked_ranged_cells
                        if unit_is_melee is False
                        else (self._match_blocked_melee_cells | self._match_blocked_ranged_cells)
                    )
                    candidates = self._build_unit_candidate_cells(
                        brain,
                        unit_name,
                        planned,
                        used_cells | blocked_for_unit,
                        safe_fallback_cells,
                    )

                    deployed_ok = False
                    deployed_cell: tuple[int, int] | None = None
                    deployed_facing = "right"
                    spawned_summon_name = ""
                    tried_cells_this_unit: list[tuple[int, int]] = []
                    bounced_cells_this_unit: list[tuple[int, int]] = []
                    for try_i, (tc, tr, tf) in enumerate(candidates):
                        tried_cells_this_unit.append((tc, tr))
                        _safe_print(
                            f"    -> 拖拽整备格#{real_bench_idx} ({unit_label}) -> 棋盘({tc},{tr}) 朝向={tf}"
                            + (f" [换格重试#{try_i}]" if try_i > 0 else "")
                        )
                        actor.deploy_from_bench(
                            real_bench_idx,
                            tc,
                            tr,
                            tf,
                            shop_expanded=cur_shop_expanded,
                            unit_name=unit_label,
                        )
                        if dry_run or not cur_occ:
                            used_cells.add((tc, tr))
                            self.occupied_board_cells.add((tc, tr))
                            if unit_name:
                                self.board_unit_records[(tc, tr)] = unit_name
                            if not dry_run:
                                # 无视觉整备占用核验时标记为待复核，避免盲拖失败演变为永久虚空干员
                                self._set_board_unit_meta(
                                    (tc, tr),
                                    unit_name,
                                    facing=tf,
                                    source="deploy_unverified",
                                    uncertain=True,
                                    inspect_status="uninspected",
                                )
                                if unit_name:
                                    self._mark_board_cell_operated(
                                        (tc, tr),
                                        unit_name,
                                        op_kind="deploy",
                                        round_num=int(st.round_num or self._last_turn_round or 0),
                                    )
                            if rem_deploy_now is not None:
                                rem_deploy_now = max(0, rem_deploy_now - 1)
                            deployed_ok = True
                            deployed_cell = (tc, tr)
                            deployed_facing = tf
                            break
                        # 部署后核验：若卡在选朝向/售出遮罩会自动原地补滑脱困，并仅在确认展开态后校验是否离开整备格！
                        cur_shop_expanded, after_occ = _ensure_expanded_and_scan(last_deploy=(tc, tr, tf))
                        if after_occ is None:
                            _safe_print("    [展开受阻] 商店未能重新展开，登记该格待回合末回核并尝试下一候选格...")
                            used_cells.add((tc, tr))
                            self._mark_board_cell_operated(
                                (tc, tr),
                                "",
                                op_kind="deploy_uncertain",
                                round_num=int(st.round_num or self._last_turn_round or 0),
                            )
                            continue
                        # 召唤者干员（如鸿雪/凯瑟琳/罗比菈塔/白铁等）上场瞬间可能自动往刚空出的整备格塞进召唤物，
                        # 导致 after_occ 总数不变且原槽位依然占用！复查 HUD remaining_deploy 是否减少即可精准区分“生成召唤物”与“真弹回”！
                        summon_spawn_confirmed = False
                        if (
                            (not bench_locked_deploy)
                            and (real_bench_idx in after_occ)
                            and (len(after_occ) >= len(cur_occ))
                            and unit_name
                            and hasattr(self.vision, "summon_owner_ops")
                            and (unit_name in self.vision.summon_owner_ops)
                            and rem_deploy_now is not None
                            and rem_deploy_now > 0
                        ):
                            chk_sum_img = _capture_frame()
                            if chk_sum_img is not None and getattr(chk_sum_img, "size", 0) > 0:
                                chk_sum_st = self.vision.read_state(context, chk_sum_img, read_shop=True, k=ui_scale)
                                if not chk_sum_st.is_rest_phase or chk_sum_st.is_ready:
                                    raise _AutoInputStopped("部署复核时已离开休整期")
                                if chk_sum_st.remaining_deploy is not None and chk_sum_st.remaining_deploy < rem_deploy_now:
                                    summon_spawn_confirmed = True
                                    _safe_print(
                                        f"    [召唤物生成感知] {unit_name} 已成功上场（剩余可放 {rem_deploy_now} -> {chk_sum_st.remaining_deploy}），"
                                        f"整备格#{real_bench_idx} 现为新生成召唤物，已隔离防误判弹回！"
                                    )
                        if (
                            bench_locked_deploy
                            or (real_bench_idx not in after_occ)
                            or (len(after_occ) < len(cur_occ))
                            or summon_spawn_confirmed
                        ):
                            cur_occ = [s for s in after_occ if s != real_bench_idx] if bench_locked_deploy else after_occ
                            used_cells.add((tc, tr))
                            self.occupied_board_cells.add((tc, tr))
                            if unit_name:
                                self.board_unit_records[(tc, tr)] = unit_name
                            if rem_deploy_now is not None:
                                rem_deploy_now = max(0, rem_deploy_now - 1)
                            deployed_ok = True
                            deployed_cell = (tc, tr)
                            deployed_facing = tf
                            if summon_spawn_confirmed:
                                # 把刚被召唤物顶替的格位记为待部署区召唤物（待消费完原干员元数据后再写入，不丢失原干员装备/精锐信息）
                                spawned_summon_name = next(
                                    (
                                        sm_n
                                        for sm_n, sm_d in (getattr(self.vision.matcher, "summon_meta", {}) or {}).items()
                                        if unit_name in (sm_d.get("owners") or ())
                                    ),
                                    "召唤物",
                                )
                                skipped_bench_slots.add(real_bench_idx)
                            break
                        used_cells.add((tc, tr))
                        bounced_cells_this_unit.append((tc, tr))
                        _safe_print(f"    [落格弹回] 整备格#{real_bench_idx} 仍在整备区（可能高台/障碍/满位），尝试换格...")
                    if deployed_ok:
                        # 地形自学习：若前面有格弹回、但在后续格成功部署（100% 排除满人口/误判），将弹回格加入本局对应近/远程避让名单！
                        if bounced_cells_this_unit and not dry_run:
                            newly_blocked: list[tuple[int, int]] = []
                            for bc_cell in bounced_cells_this_unit:
                                if bc_cell in self.occupied_board_cells or bc_cell == deployed_cell:
                                    continue
                                if unit_is_melee is False:
                                    if bc_cell not in self._match_blocked_ranged_cells:
                                        self._match_blocked_ranged_cells.add(bc_cell)
                                        newly_blocked.append(bc_cell)
                                else:
                                    if bc_cell not in self._match_blocked_melee_cells:
                                        self._match_blocked_melee_cells.add(bc_cell)
                                        newly_blocked.append(bc_cell)
                            if newly_blocked:
                                role_lbl = "远程" if unit_is_melee is False else "近战"
                                _safe_print(
                                    f"    [地形自学习] 格 {newly_blocked} 对{role_lbl}弹回已加入本局避让名单，后续不再重复尝试"
                                )
                        bmeta_dep = self._consume_bench_slot(real_bench_idx)
                        if spawned_summon_name:
                            self._record_bench_summon(real_bench_idx, spawned_summon_name, confidence=0.85)
                        if deployed_cell is not None:
                            dep_equips = list(bmeta_dep.get("equips") or [])
                            dep_eq_items = (
                                list(bmeta_dep.get("equip_items") or [])
                                if bmeta_dep.get("equip_items") is not None
                                else None
                            )
                            self._set_board_unit_meta(
                                deployed_cell,
                                unit_name,
                                elite=bmeta_dep.get("elite"),
                                facing=deployed_facing,
                                equips=dep_equips,
                                equip_items=dep_eq_items,
                                source="deploy",
                                confidence=(1.0 if unit_name else 0.0),
                                uncertain=(not bool(unit_name)),
                                inspect_status=("none" if unit_name else "uninspected"),
                            )
                            if (not dry_run) and unit_name:
                                self._mark_board_cell_operated(
                                    deployed_cell,
                                    unit_name,
                                    op_kind="deploy",
                                    round_num=int(st.round_num or self._last_turn_round or 0),
                                )
                            if dep_equips and unit_name:
                                self._rebuild_unit_equipped_items(unit_name)
                    else:
                        skipped_bench_slots.add(real_bench_idx)
                        for c_back in tried_cells_this_unit:
                            if c_back not in self.occupied_board_cells:
                                used_cells.discard(c_back)
                        # 满位快速熔断：某干员全部候选格均弹回时，复查实时可部署人数，若已满员立刻结束阶段 A 防止连续撞墙轰炸模拟器！
                        if not dry_run:
                            chk_rem_img = _capture_frame()
                            if chk_rem_img is not None and getattr(chk_rem_img, "size", 0) > 0:
                                chk_rem_st = self.vision.read_state(context, chk_rem_img, read_shop=True, k=ui_scale)
                                if not chk_rem_st.is_rest_phase or chk_rem_st.is_ready:
                                    raise _AutoInputStopped("部署复核时已离开休整期")
                                if chk_rem_st.remaining_deploy == 0:
                                    rem_deploy_now = 0
                                    _safe_print(
                                        f"    [满位熔断] 复检确认场上剩余可部署人数=0，停止继续拖放（避免无效弹回与卡顿）！"
                                    )
                                    break
                        if len(skipped_bench_slots) >= 2:
                            _safe_print("    [部署熔断] 连续 2 名干员均落格受阻，提前结束本回合上场阶段进入穿装/就绪！")
                            break
                        _safe_print(f"    [跳过受阻格] 整备格#{real_bench_idx} 连续弹回，跳过它继续部署下一格！")

            if not dry_run and not bench_locked_deploy and cur_shop_expanded:
                self._last_detected_bench_occ = list(cur_occ)
            self._last_rem_deploy_corrected = rem_deploy_now
            self._save_ai_memory_snapshot(phase="部署完成", ui_scale=ui_scale, min_interval=0.0)

            # ── 阶段 B：满员优胜劣汰换人（remaining_deploy == 0 时，同定位替换弱势干员，严禁拆掉场上唯一医疗！）──
            cur_rnd_key = int(st.round_num or self._last_turn_round or 0)
            swaps_already = self._swaps_done_by_round.get(cur_rnd_key, 0)
            if rem_deploy_now == 0 and self.board_unit_records and self.live_bench_slots and swaps_already < 2:
                max_swaps = 2 - swaps_already
                for _swap_i in range(max_swaps):
                    if not dry_run:
                        cur_shop_expanded, scanned_occ = _ensure_expanded_and_scan()
                        if not scanned_occ and not bench_locked_deploy:
                            break
                        if scanned_occ:
                            cur_occ = scanned_occ
                            if not bench_locked_deploy:
                                occ_set = set(cur_occ)
                                self.live_bench_slots = [(bs, bn) for bs, bn in self.live_bench_slots if bs in occ_set]
                                for bs_rm in list(self.live_bench_meta.keys()):
                                    if bs_rm not in occ_set:
                                        self.live_bench_meta.pop(bs_rm, None)
                    swap_pair = self._pick_swap_pair(brain, focus_fac, skipped_bench_slots, cur_occ, dry_run)
                    if swap_pair is None:
                        break
                    in_slot, in_name, in_score, weakest_cell, out_name, out_score = swap_pair

                    out_col, out_row = weakest_cell
                    recalled_meta = dict(self.board_unit_meta.get(weakest_cell) or {})
                    recalled_slot, cur_shop_expanded, occ_after_recall = self._try_recall_pair(
                        actor,
                        brain,
                        weakest_cell,
                        out_name,
                        cur_occ,
                        shop_expanded=cur_shop_expanded,
                        dry_run=dry_run,
                        rescan_fn=(None if (dry_run or bench_locked_deploy) else _ensure_expanded_and_scan),
                    )
                    if occ_after_recall is not None:
                        cur_occ = occ_after_recall
                    if recalled_slot is not None:
                        self.live_bench_slots.append((recalled_slot, out_name))
                        self.live_bench_meta[recalled_slot] = {
                            "name": out_name,
                            "elite": recalled_meta.get("elite"),
                            "equips": list(recalled_meta.get("equips") or []),
                            "equip_items": list(recalled_meta.get("equip_items") or []),
                            "confidence": float(recalled_meta.get("confidence", 1.0)),
                            "uncertain": False,
                            "inspect_status": str(recalled_meta.get("inspect_status") or "none"),
                            "source": "recall",
                        }
                        if bench_locked_deploy:
                            if recalled_slot not in self._last_detected_bench_occ:
                                self._last_detected_bench_occ.append(recalled_slot)
                            for rd_b in self._last_bench_readings:
                                if int(getattr(rd_b, "slot", -1)) == int(recalled_slot):
                                    rd_b.occupied = True
                                    rd_b.name = out_name
                                    rd_b.elite = (1 if recalled_meta.get("elite") else 0) if recalled_meta.get("elite") is not None else None
                                    rd_b.confidence = 1.0
                                    rd_b.uncertain = False
                                    rd_b.inspect_status = "confirmed"
                        skipped_bench_slots.add(recalled_slot)
                        _safe_print(
                            f"    -> 已撤回 {out_name} 至整备#{recalled_slot}，换上整备#{in_slot} {in_name}[分={in_score:.1f}]"
                        )
                    else:
                        _safe_print(
                            f"  [满员换人] 直接售出场上弱势 {out_name}@({out_col},{out_row})[分={out_score:.1f}]，"
                            f"换上整备#{in_slot} {in_name}[分={in_score:.1f}]"
                        )
                        actor.sell_board_unit(
                            out_col,
                            out_row,
                            shop_expanded=cur_shop_expanded,
                            unit_name=out_name,
                        )
                        if brain.remove_shadow_unit(out_name):
                            _safe_print(f"    [影子同步] 已从影子阵容同步移除「{out_name}」")
                    self._swaps_done_by_round[cur_rnd_key] = self._swaps_done_by_round.get(cur_rnd_key, 0) + 1

                    # 释放被换下干员占据的棋盘格，并复占刚腾出的同定位 100% 合法格！
                    self.occupied_board_cells.discard(weakest_cell)
                    self.board_unit_records.pop(weakest_cell, None)
                    self.board_unit_meta.pop(weakest_cell, None)
                    self._rebuild_unit_equipped_items(out_name)
                    used_cells.discard(weakest_cell)
                    if not dry_run:
                        self._mark_board_cell_operated(weakest_cell, "", op_kind="vacate", round_num=cur_rnd_key)

                    if not dry_run:
                        cur_shop_expanded, scanned_occ2 = _ensure_expanded_and_scan()
                        if scanned_occ2 is not None:
                            cur_occ = scanned_occ2
                        if cur_occ and in_slot not in cur_occ:
                            avail = [s for s in cur_occ if s not in skipped_bench_slots]
                            if avail:
                                in_slot = avail[0]

                    out_spec = brain.env.catalog.operators.get(out_name)
                    swap_candidates = self._build_unit_candidate_cells(
                        brain,
                        in_name,
                        planned,
                        used_cells,
                        safe_fallback_cells,
                        preferred_cell=weakest_cell,
                        prioritize_preferred=True,
                    )
                    swapped_ok = False
                    swapped_cell: tuple[int, int] | None = None
                    swapped_facing = "right"
                    swap_aborted_no_slot = False
                    sell_retried_once = False
                    for try_i, (tc, tr, tf) in enumerate(swap_candidates):
                        _safe_print(
                            f"    -> [换人落位] 整备#{in_slot} ({in_name}) -> 棋盘({tc},{tr}) 朝向={tf}"
                            + (f" [换格重试#{try_i}]" if try_i > 0 else "")
                        )
                        actor.deploy_from_bench(
                            in_slot,
                            tc,
                            tr,
                            tf,
                            shop_expanded=cur_shop_expanded,
                            unit_name=in_name,
                        )
                        if dry_run or not cur_occ:
                            used_cells.add((tc, tr))
                            self.occupied_board_cells.add((tc, tr))
                            self.board_unit_records[(tc, tr)] = in_name
                            swapped_ok = True
                            swapped_cell = (tc, tr)
                            swapped_facing = tf
                            break
                        cur_shop_expanded, after_occ = _ensure_expanded_and_scan(last_deploy=(tc, tr, tf))
                        if after_occ is not None and (bench_locked_deploy or (in_slot not in after_occ) or (len(after_occ) < len(cur_occ))):
                            cur_occ = [s for s in after_occ if s != in_slot] if bench_locked_deploy else after_occ
                            used_cells.add((tc, tr))
                            self.occupied_board_cells.add((tc, tr))
                            self.board_unit_records[(tc, tr)] = in_name
                            swapped_ok = True
                            swapped_cell = (tc, tr)
                            swapped_facing = tf
                            break
                        # 首次换人落位弹回时立刻核查实机剩余可放置人数：若仍为 0，说明刚才卖/撤未腾出人口（可能卖空了幽灵格或动画吞操作）！
                        if try_i == 0 and not dry_run:
                            chk_sw_img = _capture_frame()
                            if (
                                chk_sw_img is not None
                                and getattr(chk_sw_img, "size", 0) > 0
                                and (int(chk_sw_img.max()) - int(chk_sw_img.min())) >= 8
                            ):
                                chk_sw_st = self.vision.read_state(context, chk_sw_img, read_shop=True, k=ui_scale)
                                if not chk_sw_st.is_rest_phase or chk_sw_st.is_ready:
                                    raise _AutoInputStopped("部署复核时已离开休整期")
                                if chk_sw_st.remaining_deploy == 0:
                                    # 点击原售出格确认：真有人则补卖 1 次；确为空格则说明是幽灵格直接熔断防 6 连撞墙！
                                    can_chk_cell = bool(
                                        context is not None
                                        or getattr(self.vision, "_custom_ocr_fn", None) is not None
                                        or "inspect_point_via_detail" in self.__dict__
                                    )
                                    still_occupied_real = False
                                    if can_chk_cell and (not sell_retried_once):
                                        tap_out = self.geo.board_cell_point(
                                            out_col,
                                            out_row,
                                            actor.w,
                                            actor.h,
                                            shop_expanded=cur_shop_expanded,
                                            is_drag_start=False,
                                        )
                                        rd_out = self.inspect_point_via_detail(
                                            context,
                                            controller,
                                            actor,
                                            tap_out,
                                            expected_kind="operator",
                                            before_image=chk_sw_img,
                                            shop_expanded=cur_shop_expanded,
                                            label=f"核验换出格({out_col},{out_row})",
                                        )
                                        if rd_out.name and rd_out.kind == "operator":
                                            still_occupied_real = True
                                            sell_retried_once = True
                                            _safe_print(
                                                f"    [换人自修·补卖] 核验确认({out_col},{out_row})仍站着「{rd_out.name}」，补售 1 次后再落位！"
                                            )
                                            actor.sell_board_unit(
                                                out_col,
                                                out_row,
                                                shop_expanded=cur_shop_expanded,
                                                unit_name=rd_out.name,
                                            )
                                            cur_shop_expanded, _ = _ensure_expanded_and_scan()
                                    if not still_occupied_real:
                                        _safe_print(
                                            f"    [换人熔断·未腾出空位] 售出({out_col},{out_row})后实机剩余可放仍为 0（疑似幽灵占格），停止继续撞墙尝试！"
                                        )
                                        swap_aborted_no_slot = True
                                        break
                    if swapped_ok:
                        bmeta_sw = self._consume_bench_slot(in_slot)
                        if swapped_cell is not None:
                            sw_equips = list(bmeta_sw.get("equips") or [])
                            sw_eq_items = (
                                list(bmeta_sw.get("equip_items") or [])
                                if bmeta_sw.get("equip_items") is not None
                                else None
                            )
                            self._set_board_unit_meta(
                                swapped_cell,
                                in_name,
                                elite=bmeta_sw.get("elite"),
                                facing=swapped_facing,
                                equips=sw_equips,
                                equip_items=sw_eq_items,
                                source="swap",
                                confidence=1.0,
                                uncertain=False,
                                inspect_status="none",
                            )
                            if (not dry_run) and in_name:
                                self._mark_board_cell_operated(swapped_cell, in_name, op_kind="swap", round_num=cur_rnd_key)
                            if sw_equips:
                                self._rebuild_unit_equipped_items(in_name)
                    elif swap_aborted_no_slot:
                        # 实机根本没有空位，跳过 [换人兜底] 的二次撞墙轰炸，交由后续换人循环或回合末回核自修处理！
                        continue
                    else:
                        skipped_bench_slots.add(in_slot)
                        _safe_print(f"  [换人兜底] {in_name} 落位失败，尝试从整备区找同定位替补回填空位({out_col},{out_row})...")
                        fb_need_heal = not self._board_has_healer(brain)
                        fallback_bench = [
                            (bs, bn, self._unit_deploy_priority(brain, bn, focus_fac, need_healer=fb_need_heal))
                            for bs, bn in self.live_bench_slots
                            if bn
                            and bs != in_slot
                            and bs not in skipped_bench_slots
                            and (dry_run or not cur_occ or bs in cur_occ)
                            and (
                                out_spec is None
                                or (
                                    (fb_sp := brain.env.catalog.operators.get(bn)) is not None
                                    and fb_sp.is_melee == out_spec.is_melee
                                )
                            )
                        ]
                        fallback_bench.sort(key=lambda item: (item[2], item[0]), reverse=True)
                        if fallback_bench:
                            fb_slot, fb_name, _ = fallback_bench[0]
                            fb_cands = self._build_unit_candidate_cells(
                                brain,
                                fb_name,
                                planned,
                                used_cells,
                                safe_fallback_cells,
                                preferred_cell=weakest_cell,
                                prioritize_preferred=True,
                            )
                            fb_ok = False
                            fb_cell: tuple[int, int] | None = None
                            fb_facing = "right"
                            for tc, tr, tf in fb_cands[:2]:
                                _safe_print(f"    -> [换人兜底落位] 整备#{fb_slot} ({fb_name}) -> 棋盘({tc},{tr}) 朝向={tf}")
                                actor.deploy_from_bench(
                                    fb_slot,
                                    tc,
                                    tr,
                                    tf,
                                    shop_expanded=cur_shop_expanded,
                                    unit_name=fb_name,
                                )
                                if dry_run or not cur_occ:
                                    used_cells.add((tc, tr))
                                    self.occupied_board_cells.add((tc, tr))
                                    self.board_unit_records[(tc, tr)] = fb_name
                                    fb_ok = True
                                    fb_cell = (tc, tr)
                                    fb_facing = tf
                                    break
                                cur_shop_expanded, after_occ_fb = _ensure_expanded_and_scan(last_deploy=(tc, tr, tf))
                                if after_occ_fb is not None and (bench_locked_deploy or (fb_slot not in after_occ_fb) or (len(after_occ_fb) < len(cur_occ))):
                                    cur_occ = [s for s in after_occ_fb if s != fb_slot] if bench_locked_deploy else after_occ_fb
                                    used_cells.add((tc, tr))
                                    self.occupied_board_cells.add((tc, tr))
                                    self.board_unit_records[(tc, tr)] = fb_name
                                    fb_ok = True
                                    fb_cell = (tc, tr)
                                    fb_facing = tf
                                    break
                            if fb_ok:
                                bmeta_fb = self._consume_bench_slot(fb_slot)
                                if fb_cell is not None:
                                    fb_equips = list(bmeta_fb.get("equips") or [])
                                    fb_eq_items = (
                                        list(bmeta_fb.get("equip_items") or [])
                                        if bmeta_fb.get("equip_items") is not None
                                        else None
                                    )
                                    self._set_board_unit_meta(
                                        fb_cell,
                                        fb_name,
                                        elite=bmeta_fb.get("elite"),
                                        facing=fb_facing,
                                        equips=fb_equips,
                                        equip_items=fb_eq_items,
                                        source="swap",
                                        confidence=1.0,
                                        uncertain=False,
                                        inspect_status="none",
                                    )
                                    if (not dry_run) and fb_name:
                                        self._mark_board_cell_operated(fb_cell, fb_name, op_kind="swap", round_num=cur_rnd_key)
                                    if fb_equips:
                                        self._rebuild_unit_equipped_items(fb_name)
                        break

            # ── 阶段 B1.5：待部署区召唤物免费上场（不消耗干员部署上限，白嫖破甲/护盾/阻挡并释放整备格防满手牌！）──
            if (not dry_run) and (not bench_locked_deploy) and self.live_bench_summon_slots:
                dep_sum_cnt, cur_shop_expanded, cur_occ_sum = self._deploy_bench_summons(
                    actor,
                    brain,
                    safe_fallback_cells=safe_fallback_cells,
                    cur_occ=cur_occ,
                    shop_expanded=cur_shop_expanded,
                    dry_run=dry_run,
                    ensure_expanded_and_scan_fn=_ensure_expanded_and_scan,
                    max_summons=3,
                )
                if cur_occ_sum:
                    cur_occ = cur_occ_sum
                if dep_sum_cnt > 0:
                    _safe_print(f"  [召唤物部署完成] 共免费部署 {dep_sum_cnt} 个待部署区召唤物上场")

            # ── 阶段 B2：首领回合（R14–R15）已在场干员全员前压 ──
            boss_rnd = int(st.round_num or self._last_turn_round or 0)
            if chosen_posture == "boss_push" and self.board_unit_records and self._boss_push_done_round != boss_rnd:
                planned_boss = brain.plan_board_deployment("boss_push")
                n_mv, cur_shop_expanded = self._boss_reposition(
                    actor,
                    brain,
                    planned_boss,
                    shop_expanded=cur_shop_expanded,
                    dry_run=dry_run,
                    rescan_fn=(None if dry_run else _ensure_expanded_and_scan),
                )
                self._boss_push_done_round = boss_rnd
                _safe_print(f"  [首领前压] R{boss_rnd} 共前移 {n_mv} 名在场干员")

            # 部署/换人/前压完成后：先仅点击本回合有操作记忆的格位回核干员名并自动纠偏，若检出实机异常则立即触发主动修复闭环并复核，再补查其余未确认格位进入穿装
            if not dry_run:
                post_dep_frame = _capture_frame()
                if post_dep_frame is not None and getattr(post_dep_frame, "size", 0) > 0:
                    verify_stats_end = self._verify_operated_board_cells(
                        context,
                        controller,
                        actor,
                        post_dep_frame,
                        shop_expanded=cur_shop_expanded,
                        round_num=int(st.round_num or self._last_turn_round or 0),
                        brain=brain,
                        remaining_deploy=None,
                        allow_fallback_last_rem=False,
                    )
                    _rep_stats, cur_shop_expanded, cur_occ_rep = self._repair_after_board_verify(
                        context,
                        controller,
                        actor,
                        brain,
                        verify_stats=verify_stats_end,
                        chosen_posture=chosen_posture,
                        focus_fac=focus_fac,
                        safe_fallback_cells=safe_fallback_cells,
                        shop_expanded=cur_shop_expanded,
                        ui_scale=ui_scale,
                        round_num=int(st.round_num or self._last_turn_round or 0),
                        dry_run=dry_run,
                        capture_fn=_capture_frame,
                        ensure_expanded_and_scan_fn=_ensure_expanded_and_scan,
                    )
                    if cur_occ_rep:
                        cur_occ = cur_occ_rep
                    post_rep_frame2 = _capture_frame()
                    self._inspect_uncertain_board_cells(
                        context,
                        controller,
                        actor,
                        (post_rep_frame2 if (post_rep_frame2 is not None and getattr(post_rep_frame2, "size", 0) > 0) else post_dep_frame),
                        shop_expanded=cur_shop_expanded,
                        round_num=int(st.round_num or self._last_turn_round or 0),
                        brain=brain,
                    )
                if self.board_unit_records and "board" not in locked_deploy and hasattr(brain, "reconcile_shadow_board_from_live"):
                    brain.reconcile_shadow_board_from_live(self.board_unit_records, self.board_unit_meta)

            # ── 阶段 C：自动把第 4 行剩余未穿装备（含奖励道具/补给装备）逐件穿给场上主力 ──
            mc_end = self.read_manual_control()
            if not dry_run and not mc_end["paused"] and mc_end["auto_equip"]:
                self._auto_equip_remaining(
                    context,
                    controller,
                    actor,
                    brain,
                    model_path=model_path,
                    shop_expanded=cur_shop_expanded,
                    ui_scale=ui_scale,
                    dry_run=dry_run,
                    max_equips=5,
                )

            if not dry_run and not bench_locked_deploy and cur_shop_expanded:
                self._last_detected_bench_occ = list(cur_occ)
            if chosen_posture == "boss_push":
                self._last_planned_units = brain.plan_board_deployment("boss_push")
            else:
                self._last_planned_units = brain.plan_board_deployment(chosen_posture, locked_board=self.board_unit_records)
            self._last_posture = chosen_posture
            self._save_ai_memory_snapshot(phase="准备就绪前", ui_scale=ui_scale, min_interval=0.0)

            def _click_ready_and_confirm() -> None:
                if not _still_in_rest():
                    raise _AutoInputStopped("画面已变化，取消准备")
                actor.click_ready()
                if dry_run or not hasattr(self.vision, "read_ready_confirm_dialog"):
                    return
                chk_r_img = _capture_frame()
                if chk_r_img is None or getattr(chk_r_img, "size", 0) == 0:
                    return
                confirm_pt = self.vision.read_ready_confirm_dialog(context, chk_r_img)
                if confirm_pt is not None:
                    _safe_print(
                        f"  [自动确认就绪] 检测到剩余资金二次确认弹窗，自动点击确认 @({confirm_pt.x},{confirm_pt.y})"
                    )
                    actor.click(confirm_pt, "确认准备就绪(忽略剩余资金)")
                    actor._sleep(500)

            # ── 准备就绪前检查「人工暂停 / 每回合摆完暂停等主人纠正」──
            mc_ready = self.read_manual_control()
            if auto_ready and not mc_ready["paused"]:
                if not dry_run and mc_ready["pause_before_ready"]:
                    _safe_print(
                        "  [等待主人纠正] 本回合摆阵与穿装已完成！请在模拟器手动调整装备/站位，"
                        "或使用控制台「👆 点图穿装」，调完点「✅ 确认开打」或直接在游戏内点准备就绪！"
                    )
                    wait_start = time.monotonic()
                    while time.monotonic() - wait_start < 180.0:
                        mc_poll = self.read_manual_control()
                        if mc_poll["pending_commands"]:
                            res_wait = self.execute_manual_control(context, controller, cfg)
                            if res_wait.get("clicked_ready"):
                                break
                        if mc_poll["paused"]:
                            break
                        if not mc_poll["pause_before_ready"]:
                            _click_ready_and_confirm()
                            break
                        chk_img = _capture_frame()
                        if chk_img is not None and getattr(chk_img, "size", 0) > 0:
                            self._save_live_preview(chk_img, min_interval=0.8)
                            chk_st = self.vision.read_state(context, chk_img, read_shop=False, k=ui_scale)
                            if (not chk_st.is_rest_phase) or chk_st.is_ready:
                                _safe_print("  [主人已确认] 检测到游戏已进入就绪/开战状态，自动恢复下一回合托管！")
                                break
                        time.sleep(0.35)
                else:
                    _click_ready_and_confirm()

            # 休整回合结束时同步『打包速递(band_closeout)』每回合自动减费（-1，最低至 0）
            if "strategy_id" in locked_deploy:
                eff_strat_end = str(getattr(brain.env, "strategy_id", "") or cfg_strategy or "")
            else:
                eff_strat_end = str(cfg_strategy or getattr(brain.env, "strategy_id", "") or "")
            end_rnd = int(st.round_num or self._last_turn_round or 0)
            if eff_strat_end == "band_closeout" and end_rnd > 0 and self._closeout_cost_settled_round != end_rnd:
                self._closeout_cost = max(0, self._closeout_cost - 1)
                self._closeout_cost_settled_round = end_rnd

        return {
            "engine": brain.active_engine_name,
            "posture": chosen_posture,
            "actions": actions_taken,
            "gestures": len(actor.history) if actor else 0,
        }


def register_guarded_click(registry: Any, core: StrongholdAgentController) -> None:
    from maa.custom_action import CustomAction

    @registry.custom_action("Stronghold_GuardedClick")
    class GuardedClickAction(CustomAction):
        def run(self, context, argv):
            ok = run_custom_action_safely(
                "Stronghold_GuardedClick",
                lambda: core.execute_guarded_click(context, context.tasker.controller,
                                                   argv.custom_action_param, argv.box),
            )
            return CustomAction.RunResult(success=ok)


def _register_maa_agent() -> None:
    """向 MaaFramework AgentServer 注册自定义识别与自定义动作。"""
    from maa.agent.agent_server import AgentServer
    from maa.custom_action import CustomAction
    from maa.custom_recognition import CustomRecognition

    core = StrongholdAgentController()

    register_guarded_click(AgentServer, core)

    @AgentServer.custom_recognition("Stronghold_CheckManualControl")
    class CheckManualControlReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_manual_control(argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @AgentServer.custom_action("Stronghold_HandleManualControl")
    class HandleManualControlAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_HandleManualControl",
                lambda: core.execute_manual_control(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @AgentServer.custom_recognition("Stronghold_DetectRewardScreen")
    class DetectRewardScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_reward_decision(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @AgentServer.custom_action("Stronghold_PickReward")
    class PickRewardAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_PickReward",
                lambda: core.execute_pick_reward(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @AgentServer.custom_recognition("Stronghold_DetectBanScreen")
    class DetectBanScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, b_core, b_add = core.detect_and_store_bans(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(
                box=(0, 0, 100, 100),
                detail={"banned_core": sorted(b_core), "banned_add": sorted(b_add)},
            )

    @AgentServer.custom_recognition("Stronghold_DetectStrategyScreen")
    class DetectStrategyScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_strategy_screen(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @AgentServer.custom_action("Stronghold_PickStrategy")
    class PickStrategyAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            fb = tuple(argv.box) if getattr(argv, "node_name", "") == "Stronghold_AutoStrategyConfirm" else None
            ok = run_custom_action_safely(
                "Stronghold_PickStrategy",
                lambda: core.execute_pick_strategy(context, ctrl, argv.custom_action_param, fallback_box=fb),
            )
            return CustomAction.RunResult(success=ok)

    @AgentServer.custom_action("Stronghold_MatchFlow")
    class MatchFlowAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_MatchFlow",
                lambda: core.execute_match_flow(context, ctrl, argv.custom_action_param, box=tuple(argv.box)),
            )
            return CustomAction.RunResult(success=ok)

    @AgentServer.custom_recognition("Stronghold_CheckRestPhase")
    class CheckRestPhaseReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_rest_phase(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @AgentServer.custom_action("Stronghold_ExecuteRestTurn")
    class ExecuteRestTurnAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_ExecuteRestTurn",
                lambda: core.execute_rest_turn(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @AgentServer.custom_action("Stronghold_ScreenSelfCheck")
    class ScreenSelfCheckAction(CustomAction):
        def run(self, context, argv):
            cfg_sc = core._parse_param(getattr(argv, "custom_action_param", None))
            sc_scale = float(cfg_sc.get("ui_scale", 1.0))
            ok = run_custom_action_safely(
                "Stronghold_ScreenSelfCheck",
                lambda: core.run_screen_self_check(
                    context,
                    context.tasker.controller.post_screencap().wait().get(),
                    ui_scale=sc_scale,
                ),
            )
            return CustomAction.RunResult(success=ok)


def main() -> int:
    if "--self-test" in sys.argv:
        core = StrongholdAgentController()
        brain = core._get_brain("onnx", "models/best.onnx")
        print(f"[Self-Test OK] data={core.data_dir} | engine={brain.active_engine_name}")
        return 0

    try:
        from maa.agent.agent_server import AgentServer
    except ImportError:
        print(
            "[StrongholdMAA 错误] 当前 Python 未安装 maafw，请先运行: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    _register_maa_agent()
    sock_id = sys.argv[1] if len(sys.argv) > 1 else ""
    AgentServer.start_up(sock_id)
    AgentServer.join()
    AgentServer.shut_down()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
