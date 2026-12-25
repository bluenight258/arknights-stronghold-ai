"""
===============================================================================
StrongholdMAA V7 (2.8.01) 一键直连实机启动器（run_live.py）
===============================================================================
无需手动折腾 MFAAvalonia，直接使用 MaaFramework 原生 Python API 直连游戏：
  - 自动探测本机正在运行的《明日方舟》PC 官服桌面端（Win32 FramePool + Seize）
    以及 MuMu 12、雷电 9（增强截图 + 分段触控）和通用 ADB 模拟器；
  - 支持本地 V7 / V8 逐格选位 ONNX 模型，兼容 V6 阵型模型
  - 独立 ONNX 默认按模型决策，使用 --decision-mode assisted 可启用规则辅助
  - 两种模式均保留交易确认、触控校验和人工接管。转型接力固定使用规则辅助。

命令行快速用法：
  python -X utf8 stronghold_maa/run_live.py --mode check     # 画面与识别一键自检（绝不触控）
  python -X utf8 stronghold_maa/run_live.py --mode dry       # 单回合演练预览（只打印AI决策，绝不触控）
  python -X utf8 stronghold_maa/run_live.py --mode single    # 单回合实机辅助（摆完不自动点就绪）
  python -X utf8 stronghold_maa/run_live.py --mode auto      # 全自动卫戍协议 V7 (2.8.01) 托管
  python -X utf8 stronghold_maa/run_live.py                  # 进入中文交互菜单
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import threading
import time
from functools import wraps
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent import generic_adb, ldplayer9
from agent.runtime import LockBusy, debug_dir, file_lock
from agent.main import (
    StrongholdAgentController, cleanup_debug_cache, register_guarded_click,
    register_screen_self_check, run_custom_action_safely,
)
from agent.coop_support import (
    PLAY_MODE_COOP,
    PLAY_MODE_SOLO,
    VALID_PLAY_MODES,
    build_coop_pipeline_override,
    normalize_play_mode,
    parse_strategy_fallbacks,
)
from agent.decision import DECISION_LABELS, MODEL
from agent.onnx_brain import (
    route_decision_mode,
    ASTRA_LABEL,
    DEFAULT_AVOID_COVENANTS,
    NANA_LABEL,
    RULE_BRAIN_MODES,
)

_TOOLKIT_INITED = False
_CLEANUP_EXIT_REGISTERED = False
_STOP_FILE_ENV = "STRONGHOLD_STOP_FILE"


def _start_stop_file_watcher(on_stop: Any) -> threading.Event:
    """监听 web_ui 传入的每任务停止标记文件（跨越 Windows CREATE_NO_WINDOW 边界实时触发优雅退出）。"""
    done = threading.Event()
    raw_path = os.environ.get(_STOP_FILE_ENV, "").strip()
    if not raw_path:
        return done
    stop_path = Path(raw_path)

    def _watch() -> None:
        while not done.is_set():
            try:
                if stop_path.exists():
                    on_stop()
                    return
            except OSError:
                pass
            done.wait(0.05)

    threading.Thread(target=_watch, name="run-live-stop-watcher", daemon=True).start()
    return done


def _single_instance(fn):
    """持有内核文件锁直至任务退出。绝不按旧 PID 终止其他进程。"""
    @wraps(fn)
    def guarded(*args, **kwargs):
        lock = file_lock(debug_dir(_ROOT) / "run_live.lock", timeout=0)
        try:
            with lock:
                return fn(*args, **kwargs)
        except LockBusy:
            print("❌ 已有实机任务运行或无法取得独占锁，请先停止原任务。", flush=True)
            return 5
    return guarded


def _select_target(preference, windows, devices):
    if preference in ("auto", "adb") and devices:
        if len(devices) > 1:
            # 多开不能依赖枚举顺序，由通用通道复查在线实例并按地址选择。
            return "", None
        return "adb", devices[0]
    if preference in ("auto", "win32") and windows:
        return "win32", windows[0]
    return "", None


def _discover_targets(*, init_toolkit: bool = True) -> tuple[list[Any], list[Any]]:
    global _TOOLKIT_INITED
    # find_adb_devices 会启动 MuMuManager 等外部 Qt 程序，它们不支持测试用的 offscreen 平台。
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return [], []
    from maa.toolkit import Toolkit

    if init_toolkit and not _TOOLKIT_INITED:
        Toolkit.init_option(str(debug_dir(_ROOT).parent))
        _TOOLKIT_INITED = True
        # Toolkit.init_option 刚把旧 maafw.log 轮转为 maafw.bak.*.log，立刻清理超限历史轮转日志防止堆积上百 MB
        cleanup_debug_cache(debug_dir(_ROOT))
    windows = []
    try:
        all_wins = Toolkit.find_desktop_windows()
        _non_game_classes = ("Chrome_WidgetWin", "MozillaWindowClass", "CabinetWClass", "Notepad", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")
        for w in all_wins:
            title = getattr(w, "window_name", "") or ""
            cls = getattr(w, "class_name", "") or ""
            # 仅匹配真正的 PC 官服《明日方舟》Unity 窗口，绝不把 MuMu/雷电外层壳或浏览器标签页误当游戏抓屏！
            if any(emu in title for emu in ("MuMu", "雷电", "LDPlayer", "BlueStacks", "夜神")):
                continue
            if any(ng in cls for ng in _non_game_classes):
                continue
            is_unity = "UnityWndClass" in cls
            is_ark_title = ("明日方舟" in title) or ("Arknights" in title)
            if is_unity and is_ark_title:
                windows.insert(0, w)
    except Exception:
        pass

    adb_devices = []
    try:
        adb_devices = list(Toolkit.find_adb_devices() or [])
    except Exception:
        pass
    return windows, adb_devices


def _is_mumu_adb_target(target_obj: Any) -> bool:
    """判断 Maa Toolkit 发现的 ADB 目标是否为 MuMu 模拟器（含 MuMuPlayer v5+）。"""
    name = str(getattr(target_obj, "name", "") or "").lower()
    if "mumu" in name:
        return True
    cfg = getattr(target_obj, "config", None)
    if isinstance(cfg, dict):
        extras = cfg.get("extras")
        if isinstance(extras, dict):
            mumu = extras.get("mumu")
            if isinstance(mumu, dict) and bool(mumu.get("enable")):
                return True
    adb_path = str(getattr(target_obj, "adb_path", "") or "").lower()
    return "mumu" in adb_path


def _resolve_adb_input_methods(target_obj: Any) -> Any:
    """MuMu 只允许成对的增强通道或原生 ADB。其他设备保留框架探测结果。"""
    raw = getattr(target_obj, "input_methods", None)
    if not _is_mumu_adb_target(target_obj):
        return raw
    from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

    shots = getattr(target_obj, "screencap_methods", None)
    if (raw or 0) & Input.EmulatorExtras and (shots or 0) & Shot.EmulatorExtras:
        return Input.EmulatorExtras
    return Input.AdbShell


def _mumu_at_address(devices, address: str) -> list[Any]:
    """用在线序列号找回增强配置。多条记录指向同一地址时不能猜实例编号。"""
    matches = []
    address = generic_adb.local_address(address)
    for device in devices:
        try:
            other = generic_adb.local_address(str(getattr(device, "address", "") or ""))
        except ValueError:
            continue
        if address == other and _is_mumu_adb_target(device):
            matches.append(device)
    return matches


def _build_controller(target_kind: str, target_obj: Any):
    from maa.controller import (
        AdbController,
        MaaWin32InputMethodEnum,
        MaaWin32ScreencapMethodEnum,
        Win32Controller,
    )

    if target_kind == "adb":
        shots, config = target_obj.screencap_methods, target_obj.config
        inputs = _resolve_adb_input_methods(target_obj)
        if _is_mumu_adb_target(target_obj):
            from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

            # 防止单独构造控制器时混用增强截图和安卓默认屏触控。
            if inputs == Input.EmulatorExtras:
                shots = Shot.EmulatorExtras
                config = {**config, **generic_adb.instance_config()}
            else:
                shots, config = Shot.Encode, generic_adb.instance_config()
        return AdbController(
            adb_path=target_obj.adb_path,
            address=target_obj.address,
            screencap_methods=shots,
            input_methods=inputs,
            config=config,
        )

    return Win32Controller(
        target_obj.hwnd,
        screencap_method=MaaWin32ScreencapMethodEnum.FramePool,
        mouse_method=MaaWin32InputMethodEnum.Seize,
        keyboard_method=MaaWin32InputMethodEnum.Seize,
    )


def _pc_window_denies_input(hwnd: int) -> bool:
    """只做只读窗口查询。明确拒绝访问才拦截，超时或未知结果交给原连接流程。"""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        send = user32.SendMessageTimeoutW
        send.argtypes = (
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t),
        )
        send.restype = wintypes.LPARAM
        result = ctypes.c_size_t()
        # WM_NULL 会被提权窗口接受，不能用它判断能否交互。这里不移动鼠标、不按键。
        for query in (0x0129, 0x0084):  # WM_QUERYUISTATE / WM_NCHITTEST
            ctypes.set_last_error(0)
            if send(hwnd, query, 0, 0, 0x0002, 200, ctypes.byref(result)):
                return False
            if ctypes.get_last_error() != 5:  # ERROR_ACCESS_DENIED
                return False
        return True
    except (OSError, AttributeError, TypeError, ValueError, OverflowError):
        return False


def _pc_input_blocked(mode: str, kind: str, windows) -> bool:
    if mode not in ("auto", "single") or kind != "win32" or not windows:
        return False
    if not _pc_window_denies_input(getattr(windows[0], "hwnd", 0)):
        return False
    print(
        "❌ [PC 触控不可用] Windows 拒绝访问游戏窗口（错误 5）。能截图也可能无法点击，"
        "已在操作前停止。请确保助手和游戏权限一致。若游戏以管理员运行，请使用管理员启动入口。"
        "画面自检和手操监听仍可用。",
        flush=True,
    )
    return True


def _connect_target(preference: str, windows, devices, adb_address: str = "", ld_touch: str = "auto"):
    """返回 (实际通道, 控制器, 退出码)。重试只改变接入方式，不改变设备。"""
    kind, target = _select_target(preference, windows, devices)
    if preference == "ldplayer9" or (kind == "adb" and not adb_address and ldplayer9.is_ldplayer(target)):
        try:
            matches, error = ldplayer9.scan(devices, adb_address)
        except ValueError as exc:
            print(f"❌ {exc}", flush=True)
            return "", None, 2
        if not matches:
            print(f"❌ {error}", flush=True)
            return "", None, 2
        if len(matches) != 1:
            print("❌ 检测到多个雷电 9 实例，请在设备连接中点选实例，或通过 --adb-address 指定以下序列号之一。")
            for device in matches:
                print(f"  {device.address} · {device.name}", flush=True)
            return "", None, 2
        ctrl = ldplayer9.connect(matches[0], ld_touch)
        return "ldplayer9", ctrl, 0 if ctrl is not None else 3
    if adb_address and preference == "win32":
        print("❌ PC 窗口模式不接受 ADB 地址。", flush=True)
        return "", None, 2
    if adb_address or preference in ("adb-generic", "adb-native") or (target is None and preference in ("adb", "auto")):
        try:
            matches, error = generic_adb.scan(devices, adb_address)
        except ValueError as exc:
            print(f"❌ {exc}", flush=True)
            return "", None, 2
        if not matches:
            print(f"❌ {error}", flush=True)
            return "", None, 2
        if len(matches) > 1:
            print("❌ 检测到多个模拟器，请在「原生 ADB」或「通用 ADB」中选择实例，或使用 --adb-address 指定。", flush=True)
            return "", None, 2
        selected = matches[0]
        mumu_matches = [] if preference == "adb-native" else _mumu_at_address(devices, selected.address)
        if preference in ("auto", "adb") and not adb_address and len(mumu_matches) == 1:
            # 探测结果可能夹带离线实例。复查后唯一在线的 MuMu 仍优先走增强。
            kind, target = "adb", mumu_matches[0]
        else:
            native = preference == "adb-native" or bool(mumu_matches)
            ctrl = generic_adb.connect(selected, native_only=native)
            return ("adb-native" if native else "adb-generic"), ctrl, 0 if ctrl is not None else 3
    if target is None:
        print(f"❌ 未检测到指定通道的游戏设备（{preference}），请检查设备或切换通道。")
        return "", None, 2

    mumu = kind == "adb" and _is_mumu_adb_target(target)
    if mumu:
        from maa.controller import MaaAdbInputMethodEnum as Input

        if not getattr(target, "address", ""):
            print("❌ MuMu 实例地址缺失，请重新扫描。", flush=True)
            return kind, None, 2
        if _resolve_adb_input_methods(target) != Input.EmulatorExtras:
            print("[MuMu] 当前实例未提供完整的增强通道，改用原生 ADB 截图和触控。", flush=True)
            return _connect_target("adb-native", [], devices, target.address)

    label = "MuMu 增强" if mumu else f"{kind.upper()} 原生"
    print(f"\n[连接中] 正在通过 {label}通道连接游戏...", flush=True)
    try:
        ctrl = _build_controller(kind, target)
        if ctrl.post_connection().wait().succeeded:
            if kind != "adb" or generic_adb.has_frame(ctrl):
                if mumu:
                    print(f"[MuMu] 已连接 {target.address}，增强截图 + 增强触控。", flush=True)
                return kind, ctrl, 0
            print(f"[{label}] 截图未返回有效画面。", flush=True)
    except Exception as exc:
        print(f"[连接失败] {label}（{type(exc).__name__}）", flush=True)
    if kind == "adb" and getattr(target, "address", ""):
        retry = "原生 ADB" if mumu else "通用 ADB"
        print(f"[连接重试] 正在对原设备 {target.address} 尝试{retry}…", flush=True)
        return _connect_target("adb-native" if mumu else "adb-generic", [], devices, target.address)
    print("❌ 控制器连接失败，请确认 PC 游戏窗口未最小化或模拟器已开启本地 ADB。")
    return kind, None, 3


def _resolve_action_param(context: Any, argv: Any) -> dict[str, Any]:
    """合并节点基础 custom_action_param 与 MaaFramework override_pipeline 的平铺 attach。"""
    cfg = StrongholdAgentController._parse_param(getattr(argv, "custom_action_param", None))
    node_name = str(getattr(argv, "node_name", "") or "")
    if node_name and context is not None and hasattr(context, "get_node_data"):
        try:
            node_data = context.get_node_data(node_name)
            attach = node_data.get("attach") if isinstance(node_data, dict) else None
            if isinstance(attach, dict) and attach:
                cfg = {**cfg, **attach}
        except Exception:
            pass
    return cfg


def _register_local_resource(core: StrongholdAgentController):
    from maa.custom_action import CustomAction
    from maa.custom_recognition import CustomRecognition
    from maa.resource import Resource

    res = Resource()
    register_guarded_click(res, core)

    @res.custom_recognition("Stronghold_CheckManualControl")
    class CheckManualControlReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_manual_control(argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_HandleManualControl")
    class HandleManualControlAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_HandleManualControl",
                lambda: core.execute_manual_control(context, ctrl, _resolve_action_param(context, argv)),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_DetectRewardScreen")
    class DetectRewardScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_reward_decision(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_PickReward")
    class PickRewardAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_PickReward",
                lambda: core.execute_pick_reward(context, ctrl, _resolve_action_param(context, argv)),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_DetectBanScreen")
    class DetectBanScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, b_core, b_add = core.detect_and_store_bans(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(
                box=(0, 0, 100, 100),
                detail={"banned_core": sorted(b_core), "banned_add": sorted(b_add)},
            )

    @res.custom_recognition("Stronghold_DetectStrategyScreen")
    class DetectStrategyScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_strategy_screen(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_PickStrategy")
    class PickStrategyAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            fb = tuple(argv.box) if getattr(argv, "node_name", "") == "Stronghold_AutoStrategyConfirm" else None
            ok = run_custom_action_safely(
                "Stronghold_PickStrategy",
                lambda: core.execute_pick_strategy(context, ctrl, _resolve_action_param(context, argv), fallback_box=fb),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_action("Stronghold_MatchFlow")
    class MatchFlowAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_MatchFlow",
                lambda: core.execute_match_flow(context, ctrl, _resolve_action_param(context, argv), box=tuple(argv.box)),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_CheckRestPhase")
    class CheckRestPhaseReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_rest_phase(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_ExecuteRestTurn")
    class ExecuteRestTurnAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_ExecuteRestTurn",
                lambda: core.execute_rest_turn(context, ctrl, _resolve_action_param(context, argv)),
            )
            return CustomAction.RunResult(success=ok)

    register_screen_self_check(res, core)

    bundle_dir = _ROOT / "resource" / "base"
    if not res.post_bundle(str(bundle_dir)).wait().succeeded:
        raise RuntimeError(f"加载资源目录失败：{bundle_dir}")
    return res


_OPENING_NODES = ("Stronghold_FlowSelectSoloTab", "Stronghold_FlowEnterSoloSim", "Stronghold_FlowStartSimulation",
                  "Stronghold_FlowStartSimulationOcr", "Stronghold_FlowConfirmInfo", "Stronghold_FlowConfirmSquad")


def _at_opening_screen(tasker: Any) -> bool:
    """从游戏首页、终端、活动大厅或开局准备页启动时允许单局开局。"""
    from maa.pipeline import JOCR, JRecognitionType, JTemplateMatch

    recognizers = {
        "OCR": (JRecognitionType.OCR, JOCR),
        "TemplateMatch": (JRecognitionType.TemplateMatch, JTemplateMatch),
    }

    try:
        image = tasker.controller.post_screencap().wait().get()
        if image is None or not image.size:
            return False
        # 首页和终端有各自的二次校验。进入活动后仍须通过独立模拟和已选等级检查。
        for name in (*_OPENING_NODES, "Stronghold_FlowArknightsTerminal", "Stronghold_FlowEnterStrongholdEvent"):
            recognition = tasker.resource.get_node_data(name)["recognition"]
            if recognition["type"] not in recognizers:
                continue
            kind, params = recognizers[recognition["type"]]
            job = tasker.post_recognition(kind, params(**recognition["param"]), image)
            detail = job.wait().get()
            if detail and detail.nodes and detail.nodes[0].recognition.hit:
                return True
    except Exception as exc:
        print(f"[单局] 检查开局页失败，保留局内接管模式：{exc}", flush=True)
    return False


def _merge_pipeline_overrides(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """按节点深度合并 MaaFramework pipeline 覆写，避免仅覆写 post_delay 时冲掉 custom_action_param。"""
    merged: dict[str, Any] = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in (base or {}).items()
    }
    for node_name, node_patch in (patch or {}).items():
        if node_name in merged and isinstance(merged[node_name], dict) and isinstance(node_patch, dict):
            cur = dict(merged[node_name])
            for field, val in node_patch.items():
                if field == "custom_action_param" and isinstance(cur.get(field), dict) and isinstance(val, dict):
                    cur[field] = {**cur[field], **val}
                else:
                    cur[field] = val
            merged[node_name] = cur
        else:
            merged[node_name] = dict(node_patch) if isinstance(node_patch, dict) else node_patch
    return merged


def _build_check_override(
    ui_scale: float,
    strategy_id: str | None,
    *,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    """构造画面自检 Stronghold_ScreenSelfCheck 覆写并完整透传 play_mode。"""
    return {
        "Stronghold_ScreenSelfCheck": {
            "custom_action_param": {
                "ui_scale": ui_scale,
                "strategy_id": strategy_id,
                "play_mode": normalize_play_mode(play_mode),
            }
        }
    }


def _build_auto_override(
    auto_next: bool,
    common_param: dict[str, Any],
    *,
    at_opening: bool = False,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    """构造 Stronghold_AutoPlay 完整 pipeline 覆写，确保联机节点延迟与自定义动作参数完整并存。"""
    base = {
        "Stronghold_HandleManualControl": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_PickReward": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_PickStrategy": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_ExecuteRestTurn": {
            "custom_action_param": {**common_param, "dry_run": False, "auto_ready": True, "auto_recover": True}
        },
    }
    flow = _auto_flow_override(auto_next, common_param, at_opening=at_opening, play_mode=play_mode)
    return _merge_pipeline_overrides(base, flow)


def _auto_flow_override(
    auto_next: bool,
    common: dict[str, Any],
    *,
    at_opening: bool = False,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    # 确认准备弹窗在 OCR 与实际点击之间也可能被用户接管。
    nodes = {
        name: {"action": "Custom", "custom_action": "Stronghold_GuardedClick",
               "custom_action_param": {"step": "ready"}}
        for name in ("Stronghold_ClickConfirmBtn", "Stronghold_ClickConfirmIconFallback")
    }
    if auto_next:
        nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
    else:
        # 保留断线重连和本局选策。结算节点记账后终止管线，不点击返回主页。
        if not at_opening:
            for name in (*_OPENING_NODES, "Stronghold_FlowConfirmInfoOcr"):
                nodes[name] = {"enabled": False}
        nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
        for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
            nodes[name] = {
                "enabled": True, "next": [], "post_delay": 0,
                "custom_action_param": {"step": "settlement", "auto_next": False},
            }
    if normalize_play_mode(play_mode) == PLAY_MODE_COOP:
        coop_ovr = build_coop_pipeline_override(common)
        for node_name, patch in coop_ovr.items():
            if node_name in nodes and isinstance(nodes[node_name], dict):
                nodes[node_name] = {**nodes[node_name], **patch}
            else:
                nodes[node_name] = dict(patch)
    return nodes


@_single_instance
def run_task(
    mode: str,
    *,
    prefer_device: str = "auto",
    adb_address: str = "",
    ld_touch: str = "auto",
    prefer_hotkeys: bool = True,
    ui_scale: float = 1.0,
    strategy_id: str | None = None,
    lock_strategy: bool = False,
    strategy_fallbacks: list[str] | tuple[str, ...] | str | None = None,
    allow_model_handoff: bool = True,
    play_mode: str = PLAY_MODE_SOLO,
    map_id: str | None = None,
    avoid_covenants: list[str] | None = None,
    brain_mode: str = "onnx",
    decision_mode: str | None = None,
    model_path: str = "models/best.onnx",
    focus_faction: str | None = None,
    packet_engine: str = "native",
    packet_ref_root: str | None = None,
    auto_next: bool = True,
    farm_badges: bool = False,
    perception_mode: str = "ocr",
    packet_source: str = "",
    on_tasker_created: Any = None,
) -> int:
    global _CLEANUP_EXIT_REGISTERED
    eff_perception_mode = str(perception_mode or "ocr").strip().lower()
    if eff_perception_mode not in ("ocr", "packet_fast"):
        raise ValueError(f"不支持的感知模式：{perception_mode}")
    if mode not in ("check", "dry", "single", "auto", "advisor"):
        raise ValueError(f"不支持的运行模式：{mode}")
    if farm_badges and mode != "auto":
        raise ValueError("自动刷角标需要自动托管模式")
    if farm_badges and lock_strategy and strategy_id and strategy_id.lower() not in ("auto", "default"):
        raise ValueError("自动刷角标需要在刷满后切换策略，请先解除手选锁定")

    use_node = eff_perception_mode == "packet_fast" and packet_engine == "node"
    use_native = eff_perception_mode == "packet_fast" and not use_node
    if packet_engine not in ("native", "node"):
        raise ValueError("抓包后端只支持 native 或 node")
    if use_node:
        from agent.packet_bridge import node_backend, probe_node_sidecar
        backend = node_backend(packet_source)
        probe = probe_node_sidecar(ref_root=packet_ref_root)
        if not probe["available"]:
            print(f"[Node.js] {probe['message']}，请补齐组件或在抓包加速中选择原生后端。", flush=True)
            return 4

    res_clean = cleanup_debug_cache()
    if res_clean["freed_mb"] >= 1.0:
        print(f"[自动清理] 已回收过期调试日志/截图 {res_clean['freed_mb']:.2f} MB", flush=True)
    if not _CLEANUP_EXIT_REGISTERED:
        atexit.register(cleanup_debug_cache)
        _CLEANUP_EXIT_REGISTERED = True
    eff_play_mode = normalize_play_mode(play_mode)
    eff_fallbacks = list(parse_strategy_fallbacks(strategy_fallbacks))
    if (Path(__file__).parent / "alphaark.only").is_file() and (
            model_path != "alphaark" or brain_mode != "onnx" or focus_faction):
        raise ValueError("此便携版本仅支持 AlphaArk 模式")
    avoid_list = sorted(DEFAULT_AVOID_COVENANTS) if avoid_covenants is None else list(avoid_covenants)
    core = StrongholdAgentController()
    # Node.js 抓包沿用 "packet_fast" 以向前端/悬浮窗同步通道状态；
    # 因其不创建原生 core._packet_bridge，main.py build_ai_memory_snapshot() 会正常执行作战顾问与悬浮窗预测。
    core._perception_mode = eff_perception_mode
    core.set_play_mode(eff_play_mode)
    if brain_mode in ("astra", "nana"):
        prefix = f"{brain_mode}:"
        focus_faction = core._infer_model_focus_faction(
            model_path if model_path.lower().startswith(prefix) else "", focus_faction,
        )
        model_path = f"{brain_mode}:{focus_faction or 'auto'}"
    selected_mode = route_decision_mode(brain_mode, model_path, decision_mode)
    if selected_mode == MODEL:
        avoid_list = []
    if mode not in ("check", "advisor"):
        core.configure_runtime_lock(
            model_path=model_path,
            play_mode=eff_play_mode,
            allow_model_handoff=bool(allow_model_handoff),
            brain_mode=brain_mode,
            strategy_id=strategy_id or "",
            lock_strategy=bool(lock_strategy and strategy_id),
        )
    preview_model_path = model_path
    if brain_mode == "onnx" and model_path == "auto":
        preview_model_path, _ = core.resolve_specialist_model_path(
            "models/best.onnx",
            avoid_covenants=avoid_list,
        )
    brain = core._get_brain(
        brain_mode,
        preview_model_path,
        focus_faction=focus_faction,
        decision_mode=selected_mode,
        difficulty_mode="mode_multi_abyss" if eff_play_mode == PLAY_MODE_COOP else None,
    )
    if mode not in ("check", "advisor") and selected_mode == MODEL and brain.session is None:
        print(f"AI 原始决策无法加载 {preview_model_path}，未连接设备。请检查模型或切换规则辅助。", flush=True)
        return 4
    core._active_brain = brain
    brain.set_avoid_covenants(avoid_list)
    print("=" * 72, flush=True)
    cfg_desc = (focus_faction or "通才自动选阵") if brain_mode in (*RULE_BRAIN_MODES, "teacher") else model_path
    mode_tag = "联机模式（低延时 · 6选项动态识别 · 禁进单人）" if eff_play_mode == PLAY_MODE_COOP else "单人模式"
    perc_tag = "抓包快速模式" if use_native else "OCR 识图模式"
    if use_node:
        perc_tag = f"Node.js 抓包辅助（{backend}，数据缺失时使用 OCR）"
    print(f"🐱 StrongholdMAA 实机助手 | 感知: {perc_tag} | 玩法: {mode_tag} | 决策大脑: {brain.active_engine_name} (配置={cfg_desc})", flush=True)
    eff_lock_strategy = bool(lock_strategy and strategy_id and str(strategy_id).strip().lower() not in ("auto", "default"))
    strat_desc = (f"{strategy_id} (已锁定)" if eff_lock_strategy else strategy_id) if strategy_id else "默认"
    if farm_badges:
        print("[自动刷角标] 已开启，每局按实机角标选策，彩标换下一项，金标继续刷", flush=True)
    print(
        f"   任务: {mode} | 策略: {strat_desc} | 备选: {eff_fallbacks or '默认'} | 地图: {map_id or '自动识别'} | "
        f"自动避开: {sorted(brain.avoid_covenants) or '无'} | 快捷键: {prefer_hotkeys} | UI缩放: {int(ui_scale * 100)}% | 自动连开下一局: {auto_next}",
        flush=True,
    )
    print("=" * 72, flush=True)

    pkt_src_low = str(packet_source or "").strip().lower()
    is_offline_pkt = (
        pkt_src_low.startswith(("replay://", "pcap://"))
        or (bool(pkt_src_low) and "://" not in pkt_src_low and pkt_src_low.endswith((".jsonl", ".pcap", ".pcapng")))
    )
    use_hybrid_packet_auto = (use_native and mode == "auto" and not is_offline_pkt)

    if use_native and not use_hybrid_packet_auto:
        return _run_packet_fast_task(
            mode=mode,
            core=core,
            brain=brain,
            packet_source=packet_source,
            prefer_device=prefer_device,
            adb_address=adb_address,
            ld_touch=ld_touch,
            prefer_hotkeys=prefer_hotkeys,
            ui_scale=ui_scale,
            eff_play_mode=eff_play_mode,
            map_id=map_id,
            strategy_id=strategy_id,
        )

    from maa.tasker import Tasker

    windows, adb_devices = _discover_targets()
    print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个")
    for idx, w in enumerate(windows):
        print(f"  [Win32 #{idx}] 标题={getattr(w, 'window_name', '')} | 类名={getattr(w, 'class_name', '')}")
    target_kind, ctrl, error = _connect_target(prefer_device, windows, adb_devices, adb_address, ld_touch)
    if error:
        return error

    if _pc_input_blocked(mode, target_kind, windows):
        return 3

    res = _register_local_resource(core)
    tasker = Tasker()
    if not tasker.bind(res, ctrl) or not tasker.inited:
        print("❌ MaaFramework Tasker 初始化失败，请检查 resource/base/model/ocr 模型文件是否完整。")
        return 4

    common_param = {
        "brain": brain_mode,
        "decision_mode": selected_mode,
        "model_path": model_path,
        "focus_faction": focus_faction,
        "prefer_hotkeys": prefer_hotkeys if target_kind == "win32" else False,
        "ui_scale": ui_scale,
        "play_mode": eff_play_mode,
        "strategy_id": strategy_id,
        "lock_strategy": eff_lock_strategy,
        "strategy_fallbacks": eff_fallbacks,
        "farm_badges": bool(farm_badges),
        "allow_model_handoff": bool(allow_model_handoff),
        "map_id": map_id,
        "avoid_covenants": avoid_list,
        "info_source": "packet" if use_node else "vision",
        **({"packet_backend": backend} if use_node else {}),
        **({"packet_ref_root": packet_ref_root} if use_node and packet_ref_root else {}),
    }

    if on_tasker_created is not None:
        on_tasker_created(tasker)

    stop_requested = threading.Event()
    prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    prev_break = signal.getsignal(signal.SIGBREAK) if hasattr(signal, "SIGBREAK") else None

    def _trigger_graceful_stop() -> None:
        if stop_requested.is_set():
            return
        stop_requested.set()
        try:
            tasker.post_stop()
        except Exception:
            pass

    def _on_graceful_stop(_signum, _frame):
        _trigger_graceful_stop()

    stop_watch_done = _start_stop_file_watcher(_trigger_graceful_stop)

    def _restore_signals() -> None:
        stop_watch_done.set()
        try:
            if prev_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_term)
            if prev_break is not None and hasattr(signal, "SIGBREAK"):
                signal.signal(signal.SIGBREAK, prev_break)
        except Exception:
            pass

    try:
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_graceful_stop)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _on_graceful_stop)
    except Exception:
        pass

    if mode == "advisor":
        entry = "Stronghold_ScreenSelfCheck"
        override = _build_check_override(ui_scale, strategy_id, play_mode=eff_play_mode)
        print(f"[只读手操顾问 · {perc_tag}] 已启动只读识别与战斗预测（零触控）。", flush=True)
        try:
            if use_node:
                core.configure_info_source(common_param)
            while not stop_requested.is_set():
                job = tasker.post_task(entry, override)
                job.wait()
                if stop_requested.wait(1.0):
                    break
            return 0
        except KeyboardInterrupt:
            print("\n🛑 收到手动停止信号，已退出只读手操顾问。", flush=True)
            tasker.post_stop().wait()
            return 0
        finally:
            if use_node:
                core.close_packet_bridge()
            _restore_signals()

    if mode == "check":
        entry = "Stronghold_ScreenSelfCheck"
        override = _build_check_override(ui_scale, strategy_id, play_mode=eff_play_mode)
        print(
            f"[画面自检] 玩法模式={eff_play_mode} ({'联机' if eff_play_mode == PLAY_MODE_COOP else '单人'}) | "
            f"策略={strategy_id or '自动'} | UI缩放={int(ui_scale * 100)}%",
            flush=True,
        )
    elif mode == "dry":
        entry = "Stronghold_SingleRestTurn"
        override = {
            "Stronghold_ExecuteSingleTurn": {
                "custom_action_param": {**common_param, "dry_run": True, "auto_ready": False}
            }
        }
    elif mode == "single":
        entry = "Stronghold_SingleRestTurn"
        override = {
            "Stronghold_ExecuteSingleTurn": {
                "custom_action_param": {**common_param, "dry_run": False, "auto_ready": False}
            }
        }
    else:
        entry = "Stronghold_AutoPlay"
        at_opening = not auto_next and _at_opening_screen(tasker)
        if not auto_next:
            print("[单局] " + ("从开局界面启动" if at_opening else "接管当前对局") + "，结算后保留报告", flush=True)
        override = _build_auto_override(
            auto_next,
            common_param,
            at_opening=at_opening,
            play_mode=eff_play_mode,
        )

    packet_bridge = None
    if use_hybrid_packet_auto:
        from agent.packet_capture import create_packet_source
        from agent.packet_fast import BackgroundPacketBridge

        pkt_src = create_packet_source(packet_source)
        packet_bridge = BackgroundPacketBridge(
            pkt_src,
            owner=core,
            brain=brain,
            ack_timeout_sec=4.5,
            round_entry_settle_sec=1.5,
            ack_timeout_retries=1,
            pause_on_ack_timeout=True,
            on_status=lambda msg: print(msg, flush=True),
        )
        explicit_map_id = str(map_id or "").strip()
        explicit_strategy_id = str(strategy_id or "").strip()
        if explicit_strategy_id.lower() in ("auto", "default"):
            explicit_strategy_id = ""
        if explicit_strategy_id:
            if hasattr(packet_bridge, "seed_initial_strategy"):
                try:
                    packet_bridge.seed_initial_strategy(explicit_strategy_id, force=True)
                except TypeError:
                    packet_bridge.seed_initial_strategy(explicit_strategy_id)
            elif getattr(packet_bridge, "pf", None) is not None:
                packet_bridge.pf.state.strategy_id = explicit_strategy_id
            core.match_strategy_id = explicit_strategy_id
            if hasattr(brain, "set_strategy"):
                try:
                    brain.set_strategy(explicit_strategy_id)
                except Exception:
                    pass
            print(f"[策略预热] 已显式透传开局策略={explicit_strategy_id}（收到开局协议帧后将以协议为准）", flush=True)
        if explicit_map_id:
            try:
                packet_bridge.seed_initial_map(explicit_map_id, force=True)
            except TypeError:
                packet_bridge.seed_initial_map(explicit_map_id)
            core.match_map_id = explicit_map_id
            print(f"[地图预热] 已显式透传地图={explicit_map_id}（优先于首帧颜色启发式，收到开局协议帧 s2c:300 后将以协议为准）", flush=True)
        # 首帧获取分辨率；仅在未显式指定 --map 时执行零 OCR 颜色地图预热
        try:
            boot_job = ctrl.post_screencap().wait()
            boot_img = boot_job.get() if getattr(boot_job, "succeeded", False) else None
            if boot_img is not None and getattr(boot_img, "shape", None) is not None and len(boot_img.shape) >= 2:
                packet_bridge.set_screen_size(int(boot_img.shape[1]), int(boot_img.shape[0]))
            vis = getattr(core, "vision", None)
            if not explicit_map_id and boot_img is not None and vis is not None and hasattr(vis, "recognize_board_map"):
                for exp_flag in (True, False):
                    try:
                        det_mid, _sc, _mg = vis.recognize_board_map(boot_img, shop_expanded=exp_flag)
                    except Exception:
                        det_mid = None
                    if det_mid:
                        packet_bridge.seed_initial_map(str(det_mid).strip())
                        print(f"[地图预热] 首帧零 OCR 颜色匹配识别地图={det_mid}（收到开局协议帧 s2c:300 后将以协议为准）", flush=True)
                        break
        except Exception:
            pass
        core._perception_mode = "packet_fast"
        core._packet_bridge = packet_bridge
        packet_bridge.start()
        print(
            f"🚀 已启动混合全托管模式 [局内纯抓包极速执行 + 局外/弹窗 OCR 托管]（源={packet_source or 'live://auto'}）...",
            flush=True,
        )

    print(f"🚀 已启动任务 [{entry}]（按 Ctrl+C 可随时安全停止）...\n")
    try:
        if stop_requested.is_set():
            print("\n🛑 启动前已收到优雅停止信号，安全退出。", flush=True)
            return 0
        if use_node:
            core.configure_info_source(common_param)
        job = tasker.post_task(entry, override)
        job.wait()
        if stop_requested.is_set():
            print("\n🛑 收到优雅停止信号，已安全结束任务。", flush=True)
            return 0
        if not job.succeeded:
            print("❌ 实机任务未正常完成，请查看框架日志。", flush=True)
            return 6
        print("\n✅ 任务执行结束！")
        return 0
    except KeyboardInterrupt:
        print("\n🛑 收到手动停止信号，正在安全终止任务...")
        tasker.post_stop().wait()
        return 0
    finally:
        if use_node:
            core.close_packet_bridge()
        if packet_bridge is not None:
            try:
                packet_bridge.close()
            except Exception:
                pass
            core._packet_bridge = None
        _restore_signals()


def _run_packet_fast_task(
    *,
    mode: str,
    core: StrongholdAgentController,
    brain: Any,
    packet_source: str,
    prefer_device: str,
    adb_address: str,
    ld_touch: str,
    prefer_hotkeys: bool,
    ui_scale: float,
    eff_play_mode: str,
    map_id: str | None = None,
    strategy_id: str | None = None,
) -> int:
    """抓包快速模式专用运行入口（绝不注册或触发 OCR 节点，check/dry/advisor 零触控）。"""
    from agent.actions import ActionTimings, COOP_ACTION_TIMINGS, NativeMaaActions
    from agent.packet_capture import JsonlReplaySource, PcapReplaySource, create_packet_source
    from agent.packet_fast import PacketFastController

    source = create_packet_source(packet_source)
    is_live_stream = not isinstance(source, (JsonlReplaySource, PcapReplaySource))
    stop_event = threading.Event()
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    prev_break = signal.getsignal(signal.SIGBREAK) if hasattr(signal, "SIGBREAK") else None

    def _on_sig(_signum, _frame):
        stop_event.set()

    stop_watch_done = _start_stop_file_watcher(stop_event.set)

    def _log_status(msg: str) -> None:
        print(msg, flush=True)

    try:
        signal.signal(signal.SIGINT, _on_sig)
        if prev_term is not None:
            signal.signal(signal.SIGTERM, _on_sig)
        if prev_break is not None and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _on_sig)
    except Exception:
        pass

    explicit_map_id = str(map_id or "").strip()
    explicit_strategy_id = str(strategy_id or "").strip()
    if explicit_strategy_id.lower() in ("auto", "default"):
        explicit_strategy_id = ""

    actor = None
    boot_map_id = ""
    try:
        if mode in ("single", "auto"):
            windows, adb_devices = _discover_targets()
            print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个", flush=True)
            target_kind, ctrl, error = _connect_target(prefer_device, windows, adb_devices, adb_address, ld_touch)
            if error or ctrl is None:
                return error or 3
            if _pc_input_blocked(mode, target_kind, windows):
                return 3
            w, h = 1280, 720
            try:
                cap_job = ctrl.post_screencap().wait()
                img = cap_job.get() if getattr(cap_job, "succeeded", False) else None
                if img is not None and getattr(img, "shape", None) is not None and len(img.shape) >= 2:
                    h, w = int(img.shape[0]), int(img.shape[1])
                    vis = getattr(core, "vision", None)
                    if not explicit_map_id and vis is not None and hasattr(vis, "recognize_board_map"):
                        for expanded_flag in (True, False):
                            try:
                                det_mid, _score, _margin = vis.recognize_board_map(img, shop_expanded=expanded_flag)
                            except Exception:
                                det_mid = None
                            if det_mid:
                                boot_map_id = str(det_mid).strip()
                                break
            except Exception:
                pass
            timings = COOP_ACTION_TIMINGS if eff_play_mode == PLAY_MODE_COOP else ActionTimings()
            actor = NativeMaaActions(
                ctrl,
                core.geo,
                w,
                h,
                dry_run=False,
                ui_scale=ui_scale,
                prefer_hotkeys=(prefer_hotkeys if target_kind == "win32" else False),
                timings=timings,
                before_input=core._check_auto_input,
            )

        pf = PacketFastController(
            source,
            owner=core,
            brain=brain,
            actor=actor,
            ack_timeout_sec=(4.5 if is_live_stream else 2.5),
        )
        if explicit_strategy_id:
            if hasattr(pf, "seed_initial_strategy"):
                try:
                    pf.seed_initial_strategy(explicit_strategy_id, force=True)
                except TypeError:
                    pf.seed_initial_strategy(explicit_strategy_id)
            else:
                pf.state.strategy_id = explicit_strategy_id
            core.match_strategy_id = explicit_strategy_id
            if hasattr(brain, "set_strategy"):
                try:
                    brain.set_strategy(explicit_strategy_id)
                except Exception:
                    pass
            print(f"[策略预热] 已显式透传开局策略={explicit_strategy_id}（收到开局协议帧后将以协议为准）", flush=True)
        if explicit_map_id:
            if hasattr(pf, "seed_initial_map"):
                try:
                    pf.seed_initial_map(explicit_map_id, force=True)
                except TypeError:
                    pf.seed_initial_map(explicit_map_id)
            else:
                pf.state.map_id = explicit_map_id
            core.match_map_id = explicit_map_id
            print(f"[地图预热] 已显式透传地图={explicit_map_id}（优先于首帧颜色启发式，收到开局协议帧 s2c:300 后将以协议为准）", flush=True)
        elif mode in ("single", "auto") and boot_map_id:
            if hasattr(pf, "seed_initial_map"):
                try:
                    pf.seed_initial_map(boot_map_id, force=False)
                except TypeError:
                    pf.seed_initial_map(boot_map_id)
            else:
                pf.state.map_id = boot_map_id
            core.match_map_id = boot_map_id
            print(f"[地图预热] 首帧零 OCR 颜色匹配识别地图={boot_map_id}（收到开局协议帧 s2c:300 后将以协议为准）", flush=True)
        print(f"🚀 已启动抓包快速模式 [mode={mode}]（源={packet_source or 'auto'} · 零 OCR / 零点击查名）...", flush=True)
        if mode == "check":
            res = pf.run_check_or_dry(
                dry_run=False,
                wait_ready_sec=(20.0 if is_live_stream else 0.0),
                stop_event=stop_event,
                on_status=_log_status,
            )
        elif mode == "dry":
            res = pf.run_check_or_dry(
                dry_run=True,
                wait_ready_sec=(20.0 if is_live_stream else 0.0),
                stop_event=stop_event,
                on_status=_log_status,
            )
        elif mode == "advisor":
            res = pf.run_advisor_loop(
                stop_event=stop_event,
                exit_on_eof=True,
                exit_on_unreadable=True,
                on_status=_log_status,
            )
        elif mode == "single":
            res = pf.execute_rest_turn_packet_fast(
                {
                    "mode": "single",
                    "dry_run": False,
                    "auto_ready": False,
                    "pause_before_ready": True,
                    "wait_for_rest_phase": is_live_stream,
                    "round_entry_settle_sec": (1.5 if is_live_stream else 0.0),
                    "ack_timeout_retries": (1 if is_live_stream else 0),
                    "pause_on_ack_timeout": is_live_stream,
                    **({"map_id": explicit_map_id} if explicit_map_id else {}),
                    **({"strategy_id": explicit_strategy_id} if explicit_strategy_id else {}),
                },
                stop_event=stop_event,
                on_status=_log_status,
            )
        else:
            res = pf.run_auto_loop(
                {
                    "mode": "auto",
                    "dry_run": False,
                    "auto_ready": True,
                    "live_wait": is_live_stream,
                    "round_entry_settle_sec": (1.5 if is_live_stream else 0.0),
                    "ack_timeout_retries": (1 if is_live_stream else 0),
                    "pause_on_ack_timeout": is_live_stream,
                    **({"map_id": explicit_map_id} if explicit_map_id else {}),
                    **({"strategy_id": explicit_strategy_id} if explicit_strategy_id else {}),
                },
                stop_event=stop_event,
                on_status=_log_status,
            )

        pkt_st = res.get("packet_status") or {}
        trace_d = res.get("trace") or {}
        print(
            f"[抓包快速报告] {json.dumps({'ok': res.get('ok'), 'mode': mode, 'packet_status': pkt_st, 'trace': trace_d}, ensure_ascii=False)}",
            flush=True,
        )
        if pkt_st.get("fallback_recommended"):
            print(
                f"⚠️ 抓包通道受限（{pkt_st.get('state')}: {pkt_st.get('last_error')}），建议切换回 --perception-mode ocr。",
                flush=True,
            )
        return 0 if res.get("ok") else 6
    except KeyboardInterrupt:
        stop_event.set()
        print("\n🛑 收到手动停止信号，正在安全关闭抓包通道...", flush=True)
        return 0
    finally:
        stop_watch_done.set()
        try:
            source.close()
        except Exception:
            pass
        try:
            signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_break is not None and hasattr(signal, "SIGBREAK"):
                signal.signal(signal.SIGBREAK, prev_break)
        except Exception:
            pass


def main() -> int:
    only_alphaark = (Path(__file__).parent / "alphaark.only").is_file()
    title = "AlphaArk 实机助手（单人/联机通用）" if only_alphaark else "StrongholdMAA V7 (2.8.01) 一键直连实机启动器"
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument(
        "--mode",
        choices=["menu", "check", "dry", "single", "auto", "advisor"],
        default="menu",
        help="运行模式：check=画面自检 / dry=演练预览 / single=单回合辅助 / auto=全自动托管 / advisor=只读手操建议监听",
    )
    parser.add_argument(
        "--perception-mode",
        choices=["ocr", "packet_fast"],
        default="ocr",
        help="感知模式：ocr=传统识图模式（默认） / packet_fast=抓包快速模式（实机托管超时可点查复核）",
    )
    parser.add_argument(
        "--packet-source",
        default="",
        help="抓包数据源 URI（如 auto / replay://path.jsonl / pcap://path.pcapng / udp://127.0.0.1:19850 / ws://... / passive://...）",
    )
    parser.add_argument("--device", choices=["auto", "win32", "adb", "ldplayer9", "adb-generic", "adb-native"], default="auto", help="设备类型")
    parser.add_argument("--adb-address", default="", help="雷电 9 的 emulator-序列号，或原生 / 通用 ADB 的本机端口、地址、序列号")
    parser.add_argument("--ld-touch", choices=ldplayer9.TOUCH_MODES, default="auto",
                        help="雷电 9 分段触控，自动模式优先 Minitouch，初始化失败再尝试 MaaTouch")
    parser.add_argument("--no-hotkeys", action="store_true", help="禁用 D/X 快捷键，强制纯触控拖拽")
    parser.add_argument("--ui-scale", type=float, default=1.0, help="游戏 UI 缩放（1.0 或 0.9）")
    parser.add_argument(
        "--strategy",
        default=None,
        help="开局策略ID（支持全部 61 个官方 band_* 策略；留空自动优先复奏，未出现时顺延其他可用策略，如 band_bonus / band_amiya / band_ursus / band_kjerag2）",
    )
    parser.add_argument(
        "--lock-strategy",
        action="store_true",
        help="锁定 --strategy 指定的人工开局策略（人工优先级高于 AI，未找到或被抢时暂停，绝不改选）",
    )
    parser.add_argument("--map", default=None, help="本局地图ID（如 m01 / m04 / m10 / m12）")
    parser.add_argument(
        "--avoid-covenants",
        default="",
        help="自动避开的核心阵营（逗号分隔，如「阿戈尔,伊比利亚」；默认不避开，传 none 显式清空）",
    )
    parser.add_argument(
        "--decision-mode", choices=tuple(DECISION_LABELS),
        help=argparse.SUPPRESS if only_alphaark else
             "ONNX 决策模式。model 保留原始模型动作（默认），assisted 使用规则辅助。转型接力仅支持 assisted",
    )
    parser.add_argument(
        "--brain",
        choices=["onnx"] if only_alphaark else ["onnx", *RULE_BRAIN_MODES, "teacher"],
        default="onnx",
        help=argparse.SUPPRESS if only_alphaark else
             f"决策引擎（onnx / rule 纯规则 / astra {ASTRA_LABEL} / nana {NANA_LABEL}，teacher 为 rule 兼容别名）",
    )
    parser.add_argument(
        "--model",
        choices=["alphaark"] if only_alphaark else None,
        default="models/best.onnx",
        help="ONNX 模型路径（支持十阵营 V7 如 models/ursus_v7_grid.onnx、models/best.onnx 或 auto 按Ban自动路由）",
    )
    parser.add_argument(
        "--focus-faction",
        default=None,
        help=argparse.SUPPRESS if only_alphaark else
             "纯规则模式专精阵营（留空为通才自动看 Ban 选阵，可选 乌萨斯/萨尔贡/卡西米尔/谢拉格/莱塔尼亚/炎/伊比利亚/维多利亚/叙拉古/阿戈尔）",
    )
    parser.add_argument(
        "--play-mode",
        choices=list(VALID_PLAY_MODES),
        default=PLAY_MODE_SOLO,
        help="对局模式：solo=单人默认（三选一与正常时序）/ coop=联机模式（6选项动态识别、低延时、禁进单人、按启用顺位直跑全策略）",
    )
    parser.add_argument(
        "--strategy-fallbacks",
        default="",
        help="联机备选策略顺位（逗号分隔，支持全部 61 个官方 band_* 策略；留空使用模型默认列表；默认池内停用策略不会被 --strategy 复活，默认池外显式 --strategy 自动排首位，如 band_bonus,band_amiya,band_ursus）",
    )
    parser.add_argument(
        "--no-model-handoff",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--no-auto-next", action="store_true", help="关闭打完自动返回主页并连开下一局")
    parser.add_argument("--farm-badges", action="store_true", help="自动托管时跳过彩标策略，金标和无标继续刷")
    parser.add_argument("--packet-engine", choices=["native", "node"], default="native", help="抓包加速后端，默认原生。node 为可选 Node.js 实验后端")
    parser.add_argument("--packet-ref-root", default=None, help="参考仓 arknights-live-ref 根目录（需含 data/ 协议映射表，也可用环境变量 STRONGHOLD_REF_ROOT）")
    args = parser.parse_args()
    if args.ld_touch != "auto" and args.device != "ldplayer9":
        parser.error("--ld-touch 请搭配 --device ldplayer9 使用")
    if args.adb_address:
        if args.device not in ("auto", "adb-generic", "adb-native", "ldplayer9"):
            parser.error("--adb-address 请搭配 --device adb-native、adb-generic 或 ldplayer9 使用")
        if args.device == "auto":
            args.device = "adb-generic"
        try:
            args.adb_address = generic_adb.local_address(args.adb_address)
        except ValueError as exc:
            parser.error(str(exc))
        if args.device == "ldplayer9" and not args.adb_address.startswith("emulator-"):
            parser.error("雷电 9 请使用扫描列表中的 emulator-序列号，端口连接请改用 --device adb-generic")

    raw_avoid = (args.avoid_covenants or "").strip()
    if raw_avoid.lower() in ("", "none", "off", "false"):
        avoid_list: list[str] = []
    else:
        avoid_list = [x.strip() for x in raw_avoid.replace("，", ",").split(",") if x.strip()]

    mode = args.mode
    if mode == "menu":
        policy = "AlphaArk" if only_alphaark else "V7"
        print("\n============================================================")
        print(f"  🐱 《明日方舟·卫戍协议》{policy} 强化学习实机助手")
        print("============================================================")
        print("  [1] 画面与坐标一键自检（只看画面不点鼠标，首次必试）")
        print(f"  [2] 单回合演练预览（只打印 {policy} 决策，绝不点鼠标）")
        print("  [3] 单回合实机辅助（帮买牌摆阵，摆完等你手动点就绪）")
        print(f"  [4] 自动托管（{policy} 采购、摆阵和就绪，遇未识别界面请接管）")
        print("============================================================")
        choice = input("请输入数字选择模式 (1-4，默认 1): ").strip() or "1"
        mode = {"1": "check", "2": "dry", "3": "single", "4": "auto"}.get(choice, "check")

    return run_task(
        mode,
        prefer_device=args.device,
        adb_address=args.adb_address,
        ld_touch=args.ld_touch,
        prefer_hotkeys=not args.no_hotkeys,
        ui_scale=args.ui_scale,
        strategy_id=args.strategy,
        lock_strategy=bool(args.lock_strategy),
        strategy_fallbacks=args.strategy_fallbacks,
        allow_model_handoff=not args.no_model_handoff,
        play_mode=args.play_mode,
        map_id=args.map,
        avoid_covenants=avoid_list,
        brain_mode=args.brain,
        decision_mode=args.decision_mode,
        model_path=args.model,
        focus_faction=args.focus_faction,
        auto_next=not args.no_auto_next,
        farm_badges=args.farm_badges,
        perception_mode=args.perception_mode,
        packet_source=args.packet_source,
        packet_engine=args.packet_engine,
        packet_ref_root=args.packet_ref_root,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
