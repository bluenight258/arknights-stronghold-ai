"""
===============================================================================
StrongholdMAA V7 (2.8.01) 一键直连实机启动器（run_live.py）
===============================================================================
无需手动折腾 MFAAvalonia，直接使用 MaaFramework 原生 Python API 直连游戏：
  - 自动探测本机正在运行的《明日方舟》PC 官服桌面端（Win32 FramePool + Seize）
    以及 MuMu 12、雷电 9 / 14（增强截图 + 分段触控）和通用 ADB 模拟器；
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
import struct
import threading
import time
from functools import partial, wraps
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent import generic_adb, ldplayer9
from agent.device_discovery import (
    discover_targets as _discover_targets,
    pc_window_denies_input as _pc_window_denies_input,
    pc_window_minimized as _pc_window_minimized,
)
from agent.device_target import _window_handle, connection_result
from agent.live_restart import EXIT_CODE_AUTO_RESTART, TurnMonitor, enabled as restart_enabled
from agent.runtime import LockBusy, debug_dir, file_lock
from agent.main import (
    StrongholdAgentController, cleanup_debug_cache, register_guarded_click,
    register_briefing, register_coop_emotes, register_screen_self_check, run_custom_action_safely,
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

_CLEANUP_EXIT_REGISTERED = False


def _single_instance(fn):
    """持有内核文件锁直至任务退出。绝不按旧 PID 终止其他进程。"""
    @wraps(fn)
    def guarded(*args, **kwargs):
        lock = file_lock(debug_dir(_ROOT) / "run_live.lock", timeout=0)
        from agent.portable_assets import MARKER
        library = _ROOT / "model_library"
        if (library / "activation").exists() or (library / MARKER).exists():
            from agent.model_store import ModelStore
            try:
                ModelStore(_ROOT).recover_before_start()
            except Exception as exc:
                print(f"模型库正在更新或恢复失败（{type(exc).__name__}），已取消启动。", flush=True)
                return 5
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


_MUMU_REQUIRED_IPC_EXPORTS: frozenset[str] = frozenset(
    {
        "nemu_connect",
        "nemu_capture_display",
        "nemu_input_event_touch_down",
        "nemu_input_event_touch_move",
        "nemu_input_event_touch_up",
    }
)


def _pe_exports_contain(dll_path: Path, required: frozenset[str]) -> bool:
    """只读解析 PE32/PE32+ 导出表，绝不加载 DLL，用于确认定制版 MuMu IPC 是否含增强触控接口。"""
    try:
        # Only a small, local SDK library is expected. Keep detection bounded
        # even on a damaged install, then let the existing ADB fallback run.
        if not 0x40 <= dll_path.stat().st_size <= 64 * 1024 * 1024:
            return False
        with dll_path.open("rb") as f:
            data = f.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024 or len(data) < 0x40 or data[:2] != b"MZ":
            return False
        pe_off = struct.unpack_from("<I", data, 0x3C)[0]
        if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
            return False
        num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
        opt_sz = struct.unpack_from("<H", data, pe_off + 20)[0]
        opt_off = pe_off + 24
        if opt_off + opt_sz > len(data) or opt_sz < 2:
            return False
        magic = struct.unpack_from("<H", data, opt_off)[0]
        if magic == 0x20B:
            exp_dir_off = pe_off + 136
        elif magic == 0x10B:
            exp_dir_off = pe_off + 120
        else:
            return False
        if exp_dir_off + 8 > opt_off + opt_sz or not 1 <= num_sec <= 96:
            return False
        exp_rva = struct.unpack_from("<I", data, exp_dir_off)[0]
        if exp_rva == 0:
            return False
        sec_off = opt_off + opt_sz
        if sec_off + num_sec * 40 > len(data):
            return False
        secs: list[tuple[int, int, int]] = []
        for i in range(num_sec):
            s = sec_off + i * 40
            vsz, vrva, rsz, roff = struct.unpack_from("<IIII", data, s + 8)
            if roff + rsz > len(data):
                return False
            secs.append((vrva, rsz, roff))

        def rva2off(rva: int) -> int | None:
            for vrva, sz, roff in secs:
                if vrva <= rva < vrva + sz:
                    off = roff + (rva - vrva)
                    return off if 0 <= off < len(data) else None
            return None

        eo = rva2off(exp_rva)
        if eo is None or eo + 40 > len(data):
            return False
        num_names = struct.unpack_from("<I", data, eo + 24)[0]
        names_rva = struct.unpack_from("<I", data, eo + 32)[0]
        names_off = rva2off(names_rva)
        if names_off is None or num_names > 65536 or names_off + num_names * 4 > len(data):
            return False
        missing = {name.encode("ascii") for name in required}
        max_name = max(map(len, missing), default=0)
        for i in range(num_names):
            nrva = struct.unpack_from("<I", data, names_off + i * 4)[0]
            noff = rva2off(nrva)
            if noff is None:
                continue
            end = data.find(b"\x00", noff, noff + max_name + 1)
            if end < 0:
                continue
            missing.discard(data[noff:end])
            if not missing:
                return True
        return False
    except (OSError, struct.error, ValueError):
        return False


def _mumu_ipc_supports_touch(target_obj: Any) -> bool:
    """检查 MuMu 安装目录下的 external_renderer_ipc.dll 是否完整导出截图与触控接口。"""
    cfg = getattr(target_obj, "config", None)
    if not isinstance(cfg, dict):
        return False
    extras = cfg.get("extras")
    if not isinstance(extras, dict):
        return False
    mumu = extras.get("mumu")
    if not isinstance(mumu, dict) or mumu.get("enable") is not True:
        return False
    base_raw = str(mumu.get("path") or "").strip()
    if not base_raw:
        return False
    base = Path(base_raw)
    if not base.is_absolute():
        return False
    for rel in (
        "shell/sdk/external_renderer_ipc.dll",
        "nx_device/12.0/shell/sdk/external_renderer_ipc.dll",
        "nx_main/sdk/external_renderer_ipc.dll",
    ):
        dll = base / rel
        if dll.is_file():
            return _pe_exports_contain(dll, _MUMU_REQUIRED_IPC_EXPORTS)
    return False


def _resolve_adb_input_methods(target_obj: Any) -> Any:
    """MuMu 只允许成对的增强通道或原生 ADB。其他设备保留框架探测结果。"""
    raw = getattr(target_obj, "input_methods", None)
    if not _is_mumu_adb_target(target_obj):
        return raw
    from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

    shots = getattr(target_obj, "screencap_methods", None)
    if (shots or 0) & Shot.EmulatorExtras and (
        (raw or 0) & Input.EmulatorExtras or _mumu_ipc_supports_touch(target_obj)
    ):
        return Input.EmulatorExtras
    return Input.AdbShell


def _mumu_at_address(devices, address: str) -> list[Any]:
    """用在线序列号找回增强配置。多条记录指向同一地址时不能猜实例编号。"""
    matches = []
    address = generic_adb.local_address(address)
    if not address:
        return []
    for device in devices:
        try:
            other = generic_adb.local_address(str(getattr(device, "address", "") or ""))
        except ValueError:
            continue
        if address == other and _is_mumu_adb_target(device):
            matches.append(device)
    return matches


WIN32_INPUT_MODES: tuple[str, ...] = ("seize", "anchored_touch", "window_pos")
WIN32_INPUT_LABELS: dict[str, str] = {
    "seize": "前台独占（FramePool + Seize）",
    "anchored_touch": "后台触控（PrintWindow + AnchoredTouch，不抢鼠标）",
    "window_pos": "后台实验（PrintWindow + PostMessageWithWindowPos）",
}


def normalize_win32_input(raw: Any) -> str:
    """规范化 PC 官服 Win32 输入模式，非法值一律回退为前台 seize。"""
    val = str(raw or "").strip().lower()
    return val if val in WIN32_INPUT_MODES else "seize"


def _win32_methods_for_input(win32_input: str):
    """按输入模式返回匹配的 (screencap_method, mouse_method, keyboard_method) 三元组。"""
    from maa.controller import MaaWin32InputMethodEnum as Input, MaaWin32ScreencapMethodEnum as Shot

    mode = normalize_win32_input(win32_input)
    if mode == "anchored_touch":
        # AnchoredTouch 拖拽时会暂时调整被遮挡窗口透明度，必须搭配 PrintWindow 避免 FramePool 黑屏。
        return Shot.PrintWindow, Input.AnchoredTouch, Input.Null
    if mode == "window_pos":
        # WindowPos 会短暂挪动窗口至光标下方，需搭配 PrintWindow 保证稳定抓屏。
        return Shot.PrintWindow, Input.PostMessageWithWindowPos, Input.Null
    return Shot.FramePool, Input.Seize, Input.Seize


def _check_win32_frame_valid(ctrl: Any, win32_input: str, hwnd: int = 0) -> tuple[bool, str]:
    """启动前校验 Win32 窗口未最小化，且后台触控首帧非黑屏，避免窗口最小化或硬件渲染拒绝导致盲点。"""
    if hwnd and _pc_window_minimized(hwnd):
        deny_hint = (
            "（另检测到 Windows 拒绝访问该窗口，若游戏以管理员运行，请使用管理员启动入口）"
            if _pc_window_denies_input(hwnd)
            else ""
        )
        return False, f"游戏窗口当前已最小化，请先还原为非最小化的 16:9 窗口模式后再启动。{deny_hint}"
    if normalize_win32_input(win32_input) == "seize":
        return True, ""
    if not hasattr(ctrl, "post_screencap"):
        return True, ""
    try:
        cap = ctrl.post_screencap().wait()
        if not getattr(cap, "succeeded", False):
            return False, "Win32 后台截图失败，请确认游戏窗口未最小化且未全屏独占。"
        img = cap.get()
        if img is None or getattr(img, "size", 0) <= 0:
            return False, "Win32 后台截图为空帧，请恢复游戏窗口后重试。"
        if hasattr(img, "max") and int(img.max()) < 5:
            return False, "Win32 后台截图为黑屏，请确认游戏处于 16:9 窗口模式且未最小化。"
    except Exception as exc:
        return False, f"Win32 后台截图校验异常（{type(exc).__name__}）"
    return True, ""


def _build_controller(target_kind: str, target_obj: Any, *, win32_input: str = "seize"):
    from maa.controller import (
        AdbController,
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

    screencap_method, mouse_method, keyboard_method = _win32_methods_for_input(win32_input)
    return Win32Controller(
        target_obj.hwnd,
        screencap_method=screencap_method,
        mouse_method=mouse_method,
        keyboard_method=keyboard_method,
    )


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


def _connect_target(
    preference: str,
    windows,
    devices,
    adb_address: str = "",
    ld_touch: str = "auto",
    win32_input: str = "seize",
):
    """返回 (实际通道, 控制器, 退出码)。重试只改变接入方式，不改变设备。"""
    eff_win32_input = normalize_win32_input(win32_input)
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
            print("❌ 检测到多个雷电实例，请在设备连接中点选实例，或通过 --adb-address 指定以下序列号之一。")
            for device in matches:
                print(f"  {device.address} · {device.name}", flush=True)
            return "", None, 2
        ctrl = ldplayer9.connect(matches[0], ld_touch)
        return connection_result("ldplayer9", matches[0], ctrl)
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
            return connection_result("adb-native" if native else "adb-generic", selected, ctrl)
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

    label = (
        "MuMu 增强"
        if mumu
        else (f"Win32 · {WIN32_INPUT_LABELS[eff_win32_input]}" if kind == "win32" else f"{kind.upper()} 原生")
    )
    print(f"\n[连接中] 正在通过 {label}通道连接游戏...", flush=True)
    try:
        ctrl = _build_controller(kind, target, win32_input=eff_win32_input)
        if ctrl.post_connection().wait().succeeded:
            if kind == "win32":
                raw_hwnd = getattr(target, "hwnd", 0)
                hwnd_val = int(getattr(raw_hwnd, "value", raw_hwnd) or 0)
                ok_frame, frame_err = _check_win32_frame_valid(ctrl, eff_win32_input, hwnd_val)
                if not ok_frame:
                    print(f"❌ [{label}] {frame_err}", flush=True)
                    return kind, None, 3
                return connection_result(kind, target, ctrl)
            if kind != "adb" or generic_adb.has_frame(ctrl):
                if mumu:
                    print(f"[MuMu] 已连接 {target.address}，增强截图 + 增强触控。", flush=True)
                return connection_result(kind, target, ctrl)
            print(f"[{label}] 截图未返回有效画面。", flush=True)
    except Exception as exc:
        print(f"[连接失败] {label}（{type(exc).__name__}）", flush=True)
    if kind == "adb" and getattr(target, "address", ""):
        retry = "原生 ADB" if mumu else "通用 ADB"
        print(f"[连接重试] 正在对原设备 {target.address} 尝试{retry}…", flush=True)
        return _connect_target("adb-native" if mumu else "adb-generic", [], devices, target.address)
    if kind == "win32":
        raw_hwnd = getattr(target, "hwnd", 0)
        hwnd_val = int(getattr(raw_hwnd, "value", raw_hwnd) or 0)
        if hwnd_val and _pc_window_denies_input(hwnd_val):
            print(
                f"❌ [{label}] Windows 拒绝访问游戏窗口（错误 5），截屏与触控均需与游戏保持同等权限。"
                "若游戏以管理员运行，请改用「启动桌面端控制台(管理员·抓包推荐).bat」启动。",
                flush=True,
            )
            return kind, None, 3
        if hwnd_val and _pc_window_minimized(hwnd_val):
            print(f"❌ [{label}] 游戏窗口当前已最小化，请先还原为非最小化的 16:9 窗口模式后再启动。", flush=True)
            return kind, None, 3
    print("❌ 控制器连接失败，请确认 PC 游戏窗口未最小化或模拟器已开启本地 ADB。", flush=True)
    return kind, None, 3


def _register_local_resource(core: StrongholdAgentController, force_cpu=False):
    from maa.custom_action import CustomAction
    from maa.custom_recognition import CustomRecognition
    from agent.maa_ocr import create_ocr_resource

    from agent import gpu_settings as gpu
    res = create_ocr_resource(force_cpu=force_cpu)
    register_guarded_click(res, core)
    register_coop_emotes(res, core)

    @res.custom_recognition("Stronghold_CheckManualControl")
    class CheckManualControlReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_manual_control(argv.image, context)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_HandleManualControl")
    class HandleManualControlAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_HandleManualControl",
                lambda: core.execute_manual_control(context, ctrl, argv.custom_action_param),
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
                lambda: core.execute_pick_reward(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    register_briefing(res, core)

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
                lambda: core.execute_pick_strategy(context, ctrl, argv.custom_action_param, fallback_box=fb),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_action("Stronghold_MatchFlow")
    class MatchFlowAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller

            def execute_flow():
                cfg = core._parse_param(argv.custom_action_param)
                outcome = core.execute_match_flow(context, ctrl, cfg, box=tuple(argv.box))
                if core.match_loop_id and outcome.get("reason") in ("report_kept", "next_match_disabled"):
                    # 只在本局记账完成（或已复核返回大厅）后切断循环。暂停、空帧仍由框架重试。
                    if not context.override_next(argv.node_name, []):
                        core.loop_stop_requested = True
                        context.tasker.post_stop()  # 回调中不能同步等待自己退出
                elif not core.match_loop_id and cfg.get("step") == "settlement" and cfg.get("auto_next") is False:
                    # 单局管线原本将结算节点视作终点。旧识别框命中新黑帧时必须恢复轮询。
                    retry = outcome.get("reason") != "report_kept"
                    context.override_next(argv.node_name, ["Stronghold_AutoPlay"] if retry else [])

            ok = run_custom_action_safely("Stronghold_MatchFlow", execute_flow)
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
                lambda: core.execute_rest_turn(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    register_screen_self_check(res, core)

    bundle_dir = _ROOT / "resource" / "base"
    try:
        loaded = res.post_bundle(str(bundle_dir)).wait().succeeded
    except Exception:
        if force_cpu or not gpu.enabled("ocr"):
            raise
        loaded = False
    if not loaded:
        if not force_cpu and gpu.enabled("ocr"):
            return _register_local_resource(core, force_cpu=True)
        raise RuntimeError(f"加载资源目录失败：{bundle_dir}")
    return res


_OPENING_NODES = ("Stronghold_FlowSelectSoloTab", "Stronghold_FlowEnterSoloSim", "Stronghold_FlowStartSimulation",
                  "Stronghold_FlowStartSimulationOcr", "Stronghold_FlowConfirmInfo", "Stronghold_FlowConfirmSquad",
                  "Stronghold_PickBriefing")


# 保留资源中的 1280 基准窄框。单局预检和正式管线都按 Maa 的负坐标从右边缘定位。
_SOLO_ENTRY_ROI = [-184, 631, 170, 75]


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
        for name in (*_OPENING_NODES, "Stronghold_FlowConfirmInfoOcr", "Stronghold_FlowArknightsTerminal", "Stronghold_FlowEnterStrongholdEvent",
                     "Stronghold_FlowCoopSearch"):
            recognition = tasker.resource.get_node_data(name)["recognition"]
            if recognition["type"] not in recognizers:
                continue
            kind, params = recognizers[recognition["type"]]
            param = dict(recognition["param"])
            if name == "Stronghold_FlowEnterSoloSim":
                param["roi"] = _SOLO_ENTRY_ROI
            job = tasker.post_recognition(kind, params(**param), image)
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
        "Stronghold_PickBriefing": {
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
    nodes["Stronghold_FlowEnterSoloSim"] = {"roi": _SOLO_ENTRY_ROI}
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
        if auto_next or at_opening:
            nodes["Stronghold_FlowCoopSearch"] = {
                "enabled": True,
                "custom_action_param": {"step": "search_coop", "play_mode": PLAY_MODE_COOP,
                                        "auto_next": auto_next},
            }
        # 两种模式都可能直接到队伍页，右侧还有「继续搜寻」或「回到同盟」时主页按钮左移。
        for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr"):
            nodes.setdefault(name, {}).update({
                "roi": [735, 576, 545, 144],
                "custom_action_param": {"step": "settlement", "play_mode": PLAY_MODE_COOP,
                                        "team_report": True, "auto_next": auto_next, "label": "返回主页"},
            })
        if auto_next:
            nodes["Stronghold_SettlementReport"] = {
                "enabled": True, "next": ["Stronghold_AutoPlay"], "post_delay": 1500,
                "custom_action_param": {"step": "settlement", "play_mode": PLAY_MODE_COOP,
                                        "personal_report": True, "auto_next": True, "label": "下一步"},
            }
        coop_ovr = build_coop_pipeline_override(common)
        for node_name, patch in coop_ovr.items():
            if node_name in nodes and isinstance(nodes[node_name], dict):
                nodes[node_name] = {**nodes[node_name], **patch}
            else:
                nodes[node_name] = dict(patch)
    return nodes


def _restart_reason(core) -> str:
    if core is None or getattr(core, "loop_stop_requested", False):
        return ""
    direct = getattr(core, "_stall_reason", None)
    monitor = getattr(core, "_turn_monitor", None)
    if isinstance(direct, str) and direct:
        return direct if restart_enabled(core.read_manual_control()) else ""
    if isinstance(monitor, TurnMonitor) and monitor.reason:
        return monitor.requested(core.read_manual_control()) or ""
    return ""


def _window_pid(hwnd: int) -> int | None:
    """0 表示窗口已销毁，查询失败或平台不支持时返回 None。"""
    if sys.platform != "win32" or not hwnd:
        return None
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.windll.user32
        exists = user32.IsWindow
        exists.argtypes = (wintypes.HWND,)
        exists.restype = wintypes.BOOL
        if not exists(hwnd):
            return 0
        owner = user32.GetWindowThreadProcessId
        owner.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        owner.restype = wintypes.DWORD
        pid = wintypes.DWORD()
        if owner(hwnd, ctypes.byref(pid)) and pid.value:
            return pid.value
    except (OSError, AttributeError, TypeError, ValueError, OverflowError, ctypes.ArgumentError):
        pass
    return None


class _WindowLost(RuntimeError):
    """原窗口失效，不能自动切换到其他窗口或设备。"""


def _job_done(job):
    done = getattr(job, "done", None)
    return done() if callable(done) else done


def _check_window(hwnd: int, bound_pid: int | None, tasker, core, job=None) -> None:
    current = _window_pid(hwnd)
    if current == 0:
        reason = "已关闭"
    elif bound_pid and current and bound_pid != current:
        reason = "所属进程已更换"
    else:
        return
    # 查询期间可能已结算或收到停止请求，保留原任务结果。
    if (getattr(core, "loop_stop_requested", False) or tasker.stopping
            or (job is not None and _job_done(job))):
        return
    print(f"[安全停止] 原游戏窗口{reason}，请重新打开游戏后再启动助手。", flush=True)
    if job is not None:
        tasker.post_stop()
    raise _WindowLost


def _wait_task_interruptibly(job: Any, core=None, *, check_window=None) -> str | None:
    """定期回到 Python 主线程处理 Ctrl+C，旧版任务句柄仅支持 wait。"""
    if getattr(job, "job_id", None) == 0:
        return  # 无效任务的 done 不会变为真，交给调用方检查 succeeded。
    next_check = 0.0
    while True:
        reason = _restart_reason(core)
        if reason:
            return reason
        done = _job_done(job)
        if not isinstance(done, bool):
            job.wait()
            return
        if done:
            return
        if check_window is not None and time.monotonic() >= next_check:
            check_window(job)
            next_check = time.monotonic() + .25
        time.sleep(.05)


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
    model_priority: str = "",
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
    win32_input: str = "seize",
    target_bond: str = "",
    route_fallback_model: str = "",
    on_tasker_created: Any = None,
) -> int:
    from agent.model_router import AUTO_ROUTE_ID, SOLO20_MODEL_ID, resolve_opening

    global _CLEANUP_EXIT_REGISTERED
    eff_win32_input = normalize_win32_input(win32_input)
    eff_fallbacks = list(parse_strategy_fallbacks(strategy_fallbacks))
    eff_target_bond, strategy_id = resolve_opening(
        model_path if brain_mode == "onnx" else "", target_bond, strategy_id, farm_badges=farm_badges,
        enabled=() if lock_strategy else eff_fallbacks,
    )
    eff_fallback_model = str(route_fallback_model or "").strip() or "metav3_split_d2"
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
    if brain_mode != "onnx" or model_path == AUTO_ROUTE_ID:
        eff_target_bond = ""
    if (Path(__file__).parent / "alphaark.only").is_file() and (
            model_path != "alphaark" or brain_mode != "onnx" or focus_faction):
        raise ValueError("此便携版本仅支持 AlphaArk 模式")
    avoid_list = sorted(DEFAULT_AVOID_COVENANTS) if avoid_covenants is None else list(avoid_covenants)
    core = StrongholdAgentController()
    if mode == "auto":
        core.match_loop_id = os.environ.get("STRONGHOLD_MATCH_LOOP", "")
    core._perception_mode = eff_perception_mode
    core.set_play_mode(eff_play_mode)
    from agent.alphaark_community import community_native_status
    siracusa_ok = bool(community_native_status("siracusa_v23").get("available"))
    if model_path == AUTO_ROUTE_ID:
        from agent.model_registry import ROUTE_FALLBACK_IDS

        if eff_fallback_model not in ROUTE_FALLBACK_IDS:
            raise ValueError("智能自动路由只支持通用原生模型作为备选")
        core.configure_model_router(
            configured_model=AUTO_ROUTE_ID,
            fallback_model=eff_fallback_model,
            fallback_strategy=(strategy_id or "band_bonus"),
            target_bond="siracusaShip",
            siracusa_available=siracusa_ok,
        )
    elif eff_target_bond or model_path == SOLO20_MODEL_ID:
        core.configure_model_router(
            configured_model=model_path,
            fallback_model=eff_fallback_model,
            fallback_strategy=(strategy_id or "band_bonus"),
            target_bond=eff_target_bond,
            siracusa_available=siracusa_ok,
        )
    if brain_mode in ("astra", "nana"):
        prefix = f"{brain_mode}:"
        focus_faction = core._infer_model_focus_faction(
            model_path if model_path.lower().startswith(prefix) else "", focus_faction,
        )
        model_path = f"{brain_mode}:{focus_faction or 'auto'}"
    elif brain_mode == "mcp":
        model_path = "mcp:agent"
    selected_mode = "assisted" if brain_mode == "mcp" else route_decision_mode(brain_mode, model_path, decision_mode)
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
    if model_path == AUTO_ROUTE_ID:
        preview_model_path = eff_fallback_model
    elif model_path == SOLO20_MODEL_ID:
        if brain_mode != "onnx" or not eff_target_bond:
            raise ValueError("Solo20 需要先选择已安装的主盟约")
        strategy_id = core._opening_strategy({"model_path": model_path, "strategy_id": strategy_id})
        lock_strategy = True
    if brain_mode == "onnx" and model_path == "auto":
        preview_model_path, _ = core.resolve_specialist_model_path(
            "models/best.onnx",
            avoid_covenants=avoid_list,
        )
    if brain_mode == "onnx" and str(preview_model_path).lower().endswith(".onnx") and mode != "check":
        from agent.model_store import ModelStore
        from agent.model_catalog import ModelError
        try:
            ModelStore(_ROOT).check_play_mode(preview_model_path, eff_play_mode, verify_files=True)
        except ModelError as exc:
            print(f"模型库检查未通过，未连接设备。{exc}", flush=True)
            return 4
    brain = core._get_brain(
        brain_mode,
        preview_model_path,
        focus_faction=focus_faction,
        decision_mode=selected_mode,
        difficulty_mode="mode_multi_abyss" if eff_play_mode == PLAY_MODE_COOP else None,
    )
    if brain_mode == "mcp":
        from agent.external_llm import ApiDecisions, ConnectionProblem, ENABLE_API
        if os.environ.pop(ENABLE_API, "") == "1":
            try:
                core._mcp_bridge = ApiDecisions.receive(getattr(sys.stdin, "buffer", None))
            except ConnectionProblem as exc:
                print(str(exc), flush=True)
                return 4
            print("[API 接管] 已连接，等待合法动作列表。", flush=True)
        else:
            print("🤖 [MCP 接管] 已启用外部大模型 MCP 决策模式，请将作战台复制的提示词发给 Agent 接入。", flush=True)
    if (mode != "check" and brain_mode == "onnx" and (_ROOT / "models.on-demand").is_file()
            and str(preview_model_path).lower().endswith(".onnx") and brain.session is None):
        print("按需版未加载决策模型，未连接设备。请先在模型库安装，并用 --model 指定模型。", flush=True)
        return 4
    if mode not in ("check", "advisor") and selected_mode == MODEL and brain.session is None:
        print(f"AI 原始决策无法加载 {preview_model_path}，未连接设备。请检查模型或切换规则辅助。", flush=True)
        return 4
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
    core._live_restart_enabled = mode in ("single", "auto") and not is_offline_pkt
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
            win32_input=eff_win32_input,
            prefer_hotkeys=prefer_hotkeys,
            ui_scale=ui_scale,
            eff_play_mode=eff_play_mode,
        )

    from maa.tasker import Tasker

    windows, adb_devices = _discover_targets()
    print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个", flush=True)
    for idx, w in enumerate(windows):
        print(f"  [Win32 #{idx}] 标题={getattr(w, 'window_name', '')} | 类名={getattr(w, 'class_name', '')}", flush=True)
    target_kind, ctrl, error = _connect_target(
        prefer_device, windows, adb_devices, adb_address, ld_touch,
        **({"win32_input": eff_win32_input} if eff_win32_input != "seize" else {}),
    )
    if error:
        return error

    if _pc_input_blocked(mode, target_kind, windows):
        return 3

    # 记录连接实际使用的窗口，避免资源加载期间句柄被其他进程复用。
    hwnd = _window_handle(windows[0]) if target_kind == "win32" and windows else None
    bound_pid = _window_pid(hwnd) if hwnd else None
    if bound_pid == 0:
        print("[安全停止] 原游戏窗口已关闭，请重新打开游戏后再启动助手。", flush=True)
        return 6

    eff_prefer_hotkeys = bool(prefer_hotkeys and target_kind == "win32" and eff_win32_input == "seize")
    if target_kind == "win32" and eff_win32_input != "seize" and prefer_hotkeys:
        print(f"[Win32 后台触控] 当前模式（{eff_win32_input}）不发送键盘快捷键，已自动切换为纯坐标点击与拖拽。", flush=True)

    res = _register_local_resource(core)
    tasker = Tasker()
    if not tasker.bind(res, ctrl) or not tasker.inited:
        print("❌ MaaFramework Tasker 初始化失败，请检查 resource/base/model/ocr 模型文件是否完整。")
        return 4

    check_window = partial(_check_window, hwnd, bound_pid, tasker, core) if hwnd else None

    common_param = {
        "brain": brain_mode,
        "decision_mode": selected_mode,
        "model_path": model_path,
        "focus_faction": focus_faction,
        "prefer_hotkeys": eff_prefer_hotkeys,
        "win32_input": eff_win32_input,
        "target_bond": eff_target_bond,
        "route_fallback_model": eff_fallback_model,
        "siracusa_available": siracusa_ok,
        "ui_scale": ui_scale,
        "play_mode": eff_play_mode,
        "strategy_id": strategy_id,
        "lock_strategy": eff_lock_strategy,
        "strategy_fallbacks": eff_fallbacks,
        "farm_badges": bool(farm_badges),
        "allow_model_handoff": bool(allow_model_handoff),
        "model_priority": model_priority,
        "map_id": map_id,
        "avoid_covenants": avoid_list,
        "info_source": "packet" if use_node else "vision",
        **({"packet_backend": backend} if use_node else {}),
        **({"packet_ref_root": packet_ref_root} if use_node and packet_ref_root else {}),
    }

    if on_tasker_created is not None:
        on_tasker_created(tasker)

    if mode == "advisor":
        entry = "Stronghold_ScreenSelfCheck"
        override = _build_check_override(ui_scale, strategy_id, play_mode=eff_play_mode)
        print(f"[只读手操顾问 · {perc_tag}] 已启动只读识别与战斗预测（零触控）。", flush=True)
        try:
            if use_node:
                core.configure_info_source(common_param)
            while True:
                job = tasker.post_task(entry, override)
                _wait_task_interruptibly(job, check_window=check_window)
                time.sleep(1.0)
                if check_window is not None:
                    check_window()  # 两次只读识别之间窗口也可能已关闭。
        except _WindowLost:
            return 6
        except KeyboardInterrupt:
            print("\n🛑 收到手动停止信号，已退出只读手操顾问。", flush=True)
            tasker.post_stop().wait()
            return 0
        finally:
            if use_node:
                core.close_packet_bridge()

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
        # 工作台可在结算前改回连打，保留所有已校验的连打节点，是否点击由实时设置决定。
        override = _build_auto_override(
            bool(core.match_loop_id) or auto_next,
            common_param,
            at_opening=at_opening,
            play_mode=eff_play_mode,
        )
        core.single_opening = at_opening
        if core.match_loop_id:
            if eff_play_mode == PLAY_MODE_SOLO:
                core._solo_report_enabled = not auto_next
                override["Stronghold_SettlementReport"] = {
                    "enabled": not auto_next, "next": ["Stronghold_AutoPlay"],
                    "custom_action_param": {"step": "settlement", "report_only": True},
                }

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
        # 首回合门控早于 execute_rest_turn，不能等到首次购买后才同步缩放。
        packet_bridge.pf._sync_ui_scale(cfg={"ui_scale": ui_scale})
        # 首帧零 OCR 地图预热（<5ms RGB 模板匹配，收到开局 s2c:300 后将以协议为准）
        try:
            boot_job = ctrl.post_screencap().wait()
            boot_img = boot_job.get() if getattr(boot_job, "succeeded", False) else None
            if boot_img is not None and getattr(boot_img, "shape", None) is not None and len(boot_img.shape) >= 2:
                packet_bridge.set_screen_size(int(boot_img.shape[1]), int(boot_img.shape[0]))
            vis = getattr(core, "vision", None)
            if boot_img is not None and vis is not None and hasattr(vis, "recognize_board_map"):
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
        if use_node:
            core.configure_info_source(common_param)
        job = tasker.post_task(entry, override)
        restart = _wait_task_interruptibly(
            job, core if mode in ("auto", "single") else None, check_window=check_window,
        )
        if restart:
            print(f"[自动重启] {restart}，结束当前实机进程（75）", flush=True)
            tasker.post_stop()
            return EXIT_CODE_AUTO_RESTART
        if not job.succeeded and not getattr(core, "loop_stop_requested", False):
            print("❌ 实机任务未正常完成，请查看框架日志。", flush=True)
            return 6
        print("\n✅ 任务执行结束！")
        return 0
    except _WindowLost:
        return 6
    except KeyboardInterrupt:
        print("\n🛑 收到手动停止信号，正在安全终止任务...")
        tasker.post_stop().wait()
        return 0
    finally:
        if getattr(core, "_mcp_bridge", None) is not None:
            core._mcp_bridge.close()
            core._mcp_bridge = None
        if use_node:
            core.close_packet_bridge()
        if packet_bridge is not None:
            try:
                packet_bridge.close()
            except Exception:
                pass
            core._packet_bridge = None


def _run_packet_fast_task(
    *,
    mode: str,
    core: StrongholdAgentController,
    brain: Any,
    packet_source: str,
    prefer_device: str,
    adb_address: str,
    ld_touch: str,
    win32_input: str = "seize",
    prefer_hotkeys: bool,
    ui_scale: float,
    eff_play_mode: str,
) -> int:
    """抓包快速模式。单回合满员选卡可按需局部复核，check/dry/advisor 零触控。"""
    from agent.actions import ActionTimings, COOP_ACTION_TIMINGS, NativeMaaActions
    from agent.packet_capture import JsonlReplaySource, PcapReplaySource, create_packet_source
    from agent.packet_fast import PacketFastController

    source = create_packet_source(packet_source)
    is_live_stream = not isinstance(source, (JsonlReplaySource, PcapReplaySource))
    stop_event = threading.Event()
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

    def _on_sig(_signum, _frame):
        stop_event.set()

    def _log_status(msg: str) -> None:
        print(msg, flush=True)

    try:
        signal.signal(signal.SIGINT, _on_sig)
        if prev_term is not None:
            signal.signal(signal.SIGTERM, _on_sig)
    except Exception:
        pass

    actor = None
    boot_map_id = ""
    try:
        if mode in ("single", "auto"):
            windows, adb_devices = _discover_targets()
            print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个", flush=True)
            target_kind, ctrl, error = _connect_target(
                prefer_device, windows, adb_devices, adb_address, ld_touch,
                **({"win32_input": win32_input} if win32_input != "seize" else {}),
            )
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
                    if vis is not None and hasattr(vis, "recognize_board_map"):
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
                prefer_hotkeys=(prefer_hotkeys if target_kind == "win32" and normalize_win32_input(win32_input) == "seize" else False),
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
        if mode in ("single", "auto") and boot_map_id:
            pf.state.map_id = boot_map_id
            core.match_map_id = boot_map_id
            print(f"[地图预热] 首帧零 OCR 颜色匹配识别地图={boot_map_id}（收到开局协议帧 s2c:300 后将以协议为准）", flush=True)
        def review_context():
            from agent.maa_ocr import OfflineOCR
            return OfflineOCR(str(debug_dir()))

        review_offer = mode == "single" and is_live_stream
        review_label = "满员选卡和刷新费用按需复核" if review_offer else "零 OCR / 零点击查名"
        print(f"🚀 已启动抓包快速模式 [mode={mode}]（源={packet_source or 'auto'} · {review_label}）...", flush=True)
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
            res = pf.run_single_turn(
                {
                    "mode": "single",
                    "packet_review_context": review_context if review_offer else None,
                    "dry_run": False,
                    "auto_ready": False,
                    "pause_before_ready": True,
                    "wait_for_rest_phase": is_live_stream,
                    "round_entry_settle_sec": (1.5 if is_live_stream else 0.0),
                    "ack_timeout_retries": (1 if is_live_stream else 0),
                    "pause_on_ack_timeout": is_live_stream,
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
        if mode in ("auto", "single") and is_live_stream and not stop_event.is_set():
            reason = _restart_reason(core)
            if reason:
                print(f"[自动重启] {reason}，结束当前实机进程（75）", flush=True)
                return EXIT_CODE_AUTO_RESTART
        return 0 if res.get("ok") else 6
    except KeyboardInterrupt:
        stop_event.set()
        print("\n🛑 收到手动停止信号，正在安全关闭抓包通道...", flush=True)
        return 0
    finally:
        if getattr(core, "_mcp_bridge", None) is not None:
            core._mcp_bridge.close()
            core._mcp_bridge = None
        try:
            source.close()
        except Exception:
            pass
        try:
            signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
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
    parser.add_argument("--adb-address", default="", help="雷电 9 / 14 的 emulator-序列号，或原生 / 通用 ADB 的本机端口、地址、序列号")
    parser.add_argument("--ld-touch", choices=ldplayer9.TOUCH_MODES, default="auto",
                        help="雷电 9 / 14 分段触控，自动模式优先 Minitouch，初始化失败再尝试 MaaTouch")
    parser.add_argument("--win32-input", choices=WIN32_INPUT_MODES, default="seize",
                        help="PC 官服 Win32 输入方式：seize=前台独占（推荐）/ anchored_touch=后台触控不抢鼠标 / window_pos=后台实验")
    parser.add_argument("--target-bond", default="",
                        help="单人 1/3 简报目标保留主盟约（如 siracusaShip / 叙拉古 / yanShip / 炎）")
    parser.add_argument("--route-fallback-model", default="",
                        help="智能自动路由在叙拉古被禁时切换的备选模型（如 metav3_split_d2 / alphaark）")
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
        choices=["onnx"] if only_alphaark else ["onnx", *RULE_BRAIN_MODES, "teacher", "mcp"],
        default="onnx",
        help=argparse.SUPPRESS if only_alphaark else
             f"决策引擎（onnx / rule 纯规则 / astra {ASTRA_LABEL} / nana {NANA_LABEL} / mcp 外部大模型接管，teacher 为 rule 兼容别名）",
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
        help="开局备选策略顺位（逗号分隔，留空启用全部官方策略，锁定策略优先）",
    )
    parser.add_argument("--model-priority", default="", help="偏好被禁时的备选模型，至多三个，用逗号分隔")
    parser.add_argument(
        "--no-model-handoff",
        action="store_true",
        help="偏好策略被禁用时保留所选模型",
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
            parser.error("雷电通道请使用扫描列表中的 emulator-序列号，端口连接请改用 --device adb-generic")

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
        win32_input=args.win32_input,
        target_bond=args.target_bond,
        route_fallback_model=args.route_fallback_model,
        prefer_hotkeys=not args.no_hotkeys,
        ui_scale=args.ui_scale,
        strategy_id=args.strategy,
        lock_strategy=bool(args.lock_strategy),
        strategy_fallbacks=args.strategy_fallbacks,
        allow_model_handoff=not args.no_model_handoff,
        model_priority=args.model_priority,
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
