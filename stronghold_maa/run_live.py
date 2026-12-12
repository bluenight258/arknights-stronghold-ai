"""
===============================================================================
StrongholdMAA V7 (2.8.01) 一键直连实机启动器（run_live.py）
===============================================================================
无需手动折腾 MFAAvalonia，直接使用 MaaFramework 原生 Python API 直连游戏：
  - 自动探测本机正在运行的《明日方舟》PC 官服桌面端（Win32 FramePool + Seize）
    以及 MuMu 12 / 安卓模拟器（ADB EmulatorExtras），一键选择；
  - 自动加载本地 V7 (1227/56) 逐格选位 ONNX 大脑（兼容 V6 879/28 兜底模型 models/best.onnx，
    支持十阵营专精及 --model auto 按 Ban 自动路由，零 PyTorch 依赖，适配 2.8.01 数据）；
  - 完整融合满手牌防呆、详情栏二次确认、D刷店 / X卖牌与触控降级！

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
from functools import wraps
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.runtime import LockBusy, debug_dir, file_lock
from agent.main import StrongholdAgentController, cleanup_debug_cache, register_guarded_click, run_custom_action_safely
from agent.onnx_brain import DEFAULT_AVOID_COVENANTS

_TOOLKIT_INITED = False
_CLEANUP_EXIT_REGISTERED = False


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
        return "adb", devices[0]
    if preference in ("auto", "win32") and windows:
        return "win32", windows[0]
    return "", None


def _discover_targets(*, init_toolkit: bool = True) -> tuple[list[Any], list[Any]]:
    global _TOOLKIT_INITED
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


def _build_controller(target_kind: str, target_obj: Any):
    from maa.controller import (
        AdbController,
        MaaWin32InputMethodEnum,
        MaaWin32ScreencapMethodEnum,
        Win32Controller,
    )

    if target_kind == "adb":
        return AdbController(
            adb_path=target_obj.adb_path,
            address=target_obj.address,
            screencap_methods=target_obj.screencap_methods,
            input_methods=target_obj.input_methods,
            config=target_obj.config,
        )

    return Win32Controller(
        target_obj.hwnd,
        screencap_method=MaaWin32ScreencapMethodEnum.FramePool,
        mouse_method=MaaWin32InputMethodEnum.Seize,
        keyboard_method=MaaWin32InputMethodEnum.Seize,
    )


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
            ok = run_custom_action_safely(
                "Stronghold_MatchFlow",
                lambda: core.execute_match_flow(context, ctrl, argv.custom_action_param, box=tuple(argv.box)),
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
                lambda: core.execute_rest_turn(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_action("Stronghold_ScreenSelfCheck")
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

    bundle_dir = _ROOT / "resource" / "base"
    if not res.post_bundle(str(bundle_dir)).wait().succeeded:
        raise RuntimeError(f"加载资源目录失败：{bundle_dir}")
    return res


def _auto_flow_override(auto_next: bool, common: dict[str, Any]) -> dict[str, Any]:
    # 确认准备弹窗在 OCR 与实际点击之间也可能被用户接管。
    nodes = {
        name: {"action": "Custom", "custom_action": "Stronghold_GuardedClick",
               "custom_action_param": {"step": "ready"}}
        for name in ("Stronghold_ClickConfirmBtn", "Stronghold_ClickConfirmIconFallback")
    }
    if auto_next:
        nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
        return nodes
    # 保留断线重连和本局选策。结算节点记账后终止管线，不点击返回主页。
    for name in ("Stronghold_FlowEnterQuickSim", "Stronghold_FlowStartSimulation",
                 "Stronghold_FlowConfirmInfo", "Stronghold_FlowConfirmSquad",
                 "Stronghold_FlowConfirmInfoOcr"):
        nodes[name] = {"enabled": False}
    nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
    for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
        nodes[name] = {
            "enabled": True, "next": [], "post_delay": 0,
            "custom_action_param": {"step": "settlement", "auto_next": False},
        }
    return nodes


@_single_instance
def run_task(
    mode: str,
    *,
    prefer_device: str = "auto",
    prefer_hotkeys: bool = True,
    ui_scale: float = 1.0,
    strategy_id: str | None = None,
    map_id: str | None = None,
    avoid_covenants: list[str] | None = None,
    brain_mode: str = "onnx",
    model_path: str = "models/best.onnx",
    focus_faction: str | None = None,
    auto_next: bool = True,
    on_tasker_created: Any = None,
) -> int:
    from maa.tasker import Tasker

    global _CLEANUP_EXIT_REGISTERED
    res_clean = cleanup_debug_cache()
    if res_clean["freed_mb"] >= 1.0:
        print(f"[自动清理] 已回收过期调试日志/截图 {res_clean['freed_mb']:.2f} MB", flush=True)
    if not _CLEANUP_EXIT_REGISTERED:
        atexit.register(cleanup_debug_cache)
        _CLEANUP_EXIT_REGISTERED = True
    avoid_list = sorted(DEFAULT_AVOID_COVENANTS) if avoid_covenants is None else list(avoid_covenants)
    core = StrongholdAgentController()
    preview_model_path = model_path
    if brain_mode == "onnx" and model_path == "auto":
        preview_model_path, _ = core.resolve_specialist_model_path(
            "models/best.onnx",
            avoid_covenants=avoid_list,
        )
    brain = core._get_brain(brain_mode, preview_model_path, focus_faction=focus_faction)
    brain.set_avoid_covenants(avoid_list)
    print("=" * 72, flush=True)
    cfg_desc = (focus_faction or "通才自动选阵") if brain_mode in ("rule", "teacher") else model_path
    print(f"🐱 StrongholdMAA V7 (2.8.01) 实机助手 | 决策大脑: {brain.active_engine_name} (配置={cfg_desc})", flush=True)
    print(
        f"   模式: {mode} | 策略: {strategy_id or '默认'} | 地图: {map_id or '默认'} | "
        f"自动避开: {sorted(brain.avoid_covenants) or '无'} | 快捷键: {prefer_hotkeys} | UI缩放: {int(ui_scale * 100)}% | 自动连开下一局: {auto_next}",
        flush=True,
    )
    print("=" * 72, flush=True)

    windows, adb_devices = _discover_targets()
    print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个")
    for idx, w in enumerate(windows):
        print(f"  [Win32 #{idx}] 标题={getattr(w, 'window_name', '')} | 类名={getattr(w, 'class_name', '')}")
    for idx, d in enumerate(adb_devices):
        print(f"  [ADB   #{idx}] 名称={getattr(d, 'name', '')} | 地址={getattr(d, 'address', '')}")

    target_kind, target_obj = _select_target(prefer_device, windows, adb_devices)
    if target_obj is None:
        print(f"❌ 未检测到指定通道的游戏设备（{prefer_device}），请检查设备或切换通道。")
        return 2

    print(f"\n[连接中] 正在通过 {target_kind.upper()} 原生通道连接游戏...")
    ctrl = _build_controller(target_kind, target_obj)
    if not ctrl.post_connection().wait().succeeded:
        print("❌ 控制器连接失败！若连接 PC 官服请确认以管理员身份或非最小化运行，若连接模拟器请确认已开启 ADB。")
        return 3

    res = _register_local_resource(core)
    tasker = Tasker()
    if not tasker.bind(res, ctrl) or not tasker.inited:
        print("❌ MaaFramework Tasker 初始化失败，请检查 resource/base/model/ocr 模型文件是否完整。")
        return 4

    common_param = {
        "brain": brain_mode,
        "model_path": model_path,
        "focus_faction": focus_faction,
        "prefer_hotkeys": prefer_hotkeys if target_kind == "win32" else False,
        "ui_scale": ui_scale,
        "strategy_id": strategy_id,
        "map_id": map_id,
        "avoid_covenants": avoid_list,
    }

    if on_tasker_created is not None:
        on_tasker_created(tasker)

    if mode == "check":
        entry = "Stronghold_ScreenSelfCheck"
        override = {
            "Stronghold_ScreenSelfCheck": {
                "custom_action_param": {"ui_scale": ui_scale}
            }
        }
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
        override = {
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
                "custom_action_param": {**common_param, "dry_run": False, "auto_ready": True}
            },
        }
        override.update(_auto_flow_override(auto_next, common_param))

    print(f"🚀 已启动任务 [{entry}]（按 Ctrl+C 可随时安全停止）...\n")
    try:
        job = tasker.post_task(entry, override)
        job.wait()
        if not job.succeeded:
            print("❌ 实机任务未正常完成，请查看框架日志。", flush=True)
            return 6
        print("\n✅ 任务执行结束！")
        return 0
    except KeyboardInterrupt:
        print("\n🛑 收到手动停止信号，正在安全终止任务...")
        tasker.post_stop().wait()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="StrongholdMAA V7 (2.8.01) 一键直连实机启动器")
    parser.add_argument(
        "--mode",
        choices=["menu", "check", "dry", "single", "auto"],
        default="menu",
        help="运行模式：check=画面自检 / dry=演练预览 / single=单回合辅助 / auto=全自动托管",
    )
    parser.add_argument("--device", choices=["auto", "win32", "adb"], default="auto", help="设备类型")
    parser.add_argument("--no-hotkeys", action="store_true", help="禁用 D/X 快捷键，强制纯触控拖拽")
    parser.add_argument("--ui-scale", type=float, default=1.0, help="游戏 UI 缩放（1.0 或 0.9）")
    parser.add_argument(
        "--strategy",
        default=None,
        help="本局开局策略ID（如 band_amiya / band_ioleta / band_kjerag2 / band_clementia / band_closeout）",
    )
    parser.add_argument("--map", default=None, help="本局地图ID（如 m01 / m04 / m10 / m12）")
    parser.add_argument(
        "--avoid-covenants",
        default="",
        help="自动避开的核心阵营（逗号分隔，如「阿戈尔,伊比利亚」；默认不避开，传 none 显式清空）",
    )
    parser.add_argument(
        "--brain",
        choices=["onnx", "rule", "teacher"],
        default="onnx",
        help="决策引擎（onnx / rule 纯规则；teacher 为 rule 兼容别名）",
    )
    parser.add_argument(
        "--model",
        default="models/best.onnx",
        help="ONNX 模型路径（支持十阵营 V7 如 models/ursus_v7_grid.onnx、models/best.onnx 或 auto 按Ban自动路由）",
    )
    parser.add_argument(
        "--focus-faction",
        default=None,
        help="纯规则模式专精阵营（留空为通才自动看 Ban 选阵，可选 乌萨斯/萨尔贡/卡西米尔/谢拉格/莱塔尼亚/炎/伊比利亚/维多利亚/叙拉古/阿戈尔）",
    )
    parser.add_argument("--no-auto-next", action="store_true", help="关闭打完自动返回主页并连开下一局")
    args = parser.parse_args()

    raw_avoid = (args.avoid_covenants or "").strip()
    if raw_avoid.lower() in ("", "none", "off", "false"):
        avoid_list: list[str] = []
    else:
        avoid_list = [x.strip() for x in raw_avoid.replace("，", ",").split(",") if x.strip()]

    mode = args.mode
    if mode == "menu":
        print("\n============================================================")
        print("  🐱 《明日方舟·卫戍协议》V7 (2.8.01) 强化学习实机助手")
        print("============================================================")
        print("  [1] 画面与坐标一键自检（只看画面不点鼠标，首次必试）")
        print("  [2] 单回合演练预览（只打印 V7 AI 决策，绝不点鼠标）")
        print("  [3] 单回合实机辅助（帮买牌摆阵，摆完等你手动点就绪）")
        print("  [4] 全自动卫戍托管（V7 全程自主运营 + 逐格摆阵 + 自动开打）")
        print("============================================================")
        choice = input("请输入数字选择模式 (1-4，默认 1): ").strip() or "1"
        mode = {"1": "check", "2": "dry", "3": "single", "4": "auto"}.get(choice, "check")

    return run_task(
        mode,
        prefer_device=args.device,
        prefer_hotkeys=not args.no_hotkeys,
        ui_scale=args.ui_scale,
        strategy_id=args.strategy,
        map_id=args.map,
        avoid_covenants=avoid_list,
        brain_mode=args.brain,
        model_path=args.model,
        focus_faction=args.focus_faction,
        auto_next=not args.no_auto_next,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
