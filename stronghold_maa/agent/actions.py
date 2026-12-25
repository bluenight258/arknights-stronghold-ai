"""
===============================================================================
MaaFramework 原生原子级触控与快捷键执行层（actions.py）
===============================================================================
融合 MaaFramework 原生通道与 Ancientea/MaaAutoReverse 实机买卖牌最佳实践：
  - 零 adb shell input 子进程回退、零全局截图锁阻塞；
  - 支持 dry_run 演练模式（打印完整像素坐标、按键与手势序列，零实机输入）；
  - 买卡采用高速双连击（可配防断触间隔）；
  - 刷店优先发送 D 键（VK_D=0x44）、卖牌优先采用「单击选中 + 等待焦点稳定 + X 键（VK_X=0x58）」，
    若当前控制器不支持键盘（例如纯触控安卓模拟器），自动无缝降级为原版点击刷新 / 拖拽出售！
  - 新增 buy_and_sell_card 一键倒转方法：结合 vision.find_hand_change_slot 均值+方差定位刚买入干员、
    满手牌漏键 3 次自动重试与置灰假刷新拦截！
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property, wraps
from typing import Any, Callable, ContextManager, Iterable

from .geometry import PixelPoint, StrongholdGeometry

# Windows Virtual-Key Codes（MaaFramework Win32 / 支持键位的模拟器原生兼容）
VK_D = 0x44
VK_F = 0x46
VK_X = 0x58


@dataclass(frozen=True)
class ActionTimings:
    """可调动画与防断触时序配置（单位：毫秒，参考 MaaAutoReverse advanced_config.json）。"""

    double_click_interval_ms: int = 45
    sell_click_wait_ms: int = 40
    key_hold_ms: int = 50
    post_buy_wait_ms: int = 380
    post_sell_wait_ms: int = 260
    post_refresh_wait_ms: int = 340
    action_interval_ms: int = 90
    max_sell_retries: int = 3


# 联机紧凑时序：仅在联机模式启用，缩短轮询与动作间等待，同时保留完整买卖回执校验与防重买防误卖安全护栏
COOP_ACTION_TIMINGS = ActionTimings(
    double_click_interval_ms=35,
    sell_click_wait_ms=30,
    key_hold_ms=40,
    post_buy_wait_ms=220,
    post_sell_wait_ms=180,
    post_refresh_wait_ms=220,
    action_interval_ms=55,
    max_sell_retries=3,
)


@dataclass(frozen=True)
class RecordedGesture:
    kind: str  # "click" | "move" | "swipe" | "key" | "wait"
    detail: str
    coords: tuple[int, ...] = ()


class AutoInputStopped(Exception):
    """暂停、手动接管或已离开休整期，不得继续模拟后续动作。"""


class InputChannelError(RuntimeError):
    """触控结果未知，必须停止本轮输入，避免重复购买、拖动或就绪。"""


class LDPlayerTouchError(InputChannelError):
    """雷电输入结果不确定，暂停自动操作，避免补发手势或直接就绪。"""


def _board_drag(method):
    """Only automatic OCR board gestures get a temporary camera change."""
    @wraps(method)
    def wrapped(self, *args, shop_expanded: bool, **kwargs):
        if self.drag_view is None or self.dry_run:
            return method(self, *args, shop_expanded=shop_expanded, **kwargs)
        with self.drag_view(self, shop_expanded) as expanded:
            if expanded != shop_expanded:
                # Both points were sampled before the drawer moved.
                kwargs.pop("grip", None)
                kwargs.pop("target_point", None)
            return method(self, *args, shop_expanded=expanded, **kwargs)
    return wrapped


class NativeMaaActions:
    """封装全部卫戍协议原生 MAA 触控与快捷键手势（买卡/倒转/升本/刷店/冻结/卖人/穿装备/部署+定朝向/准备就绪）。"""

    def __init__(
        self,
        controller: Any,
        geometry: StrongholdGeometry,
        width: int,
        height: int,
        *,
        dry_run: bool = False,
        ui_scale: float = 1.0,
        prefer_hotkeys: bool = True,
        timings: ActionTimings | None = None,
        before_input: Callable[[], None] | None = None,
    ):
        self.ctrl = controller
        self.before_input = before_input
        self.drag_view: Callable[[NativeMaaActions, bool], ContextManager[bool]] | None = None
        self.geo = geometry
        self.w = width
        self.h = height
        self.dry_run = dry_run
        self.k = ui_scale
        self.prefer_hotkeys = prefer_hotkeys
        self._hotkeys_supported: bool = True
        self._drawer_open_count: int = 0
        self._drawer_close_count: int = 0
        self.timings = timings or ActionTimings()
        self.history: list[RecordedGesture] = []

    def _check_input(self) -> None:
        if not self.dry_run and self.before_input is not None:
            self.before_input()

    def _sleep(self, ms: int) -> None:
        self.history.append(RecordedGesture("wait", f"等待 {ms}ms", (ms,)))
        if not self.dry_run and ms > 0:
            time.sleep(ms / 1000.0)

    def click(self, pt: PixelPoint, label: str = "") -> Any:
        self.history.append(RecordedGesture("click", f"点击 {label} ({pt.x}, {pt.y})", (pt.x, pt.y)))
        if self.dry_run or self.ctrl is None:
            return
        self._check_input()
        return self._touch("点击", self.ctrl.post_click, pt.x, pt.y)

    def swipe(self, p0: PixelPoint, p1: PixelPoint, duration_ms: int = 340, label: str = "") -> None:
        self.history.append(
            RecordedGesture(
                "swipe",
                f"滑动 {label} ({p0.x},{p0.y})->({p1.x},{p1.y}) {duration_ms}ms",
                (p0.x, p0.y, p1.x, p1.y, duration_ms),
            )
        )
        if self.dry_run or self.ctrl is None:
            return
        self._check_input()
        self._touch("滑动", self.ctrl.post_swipe, p0.x, p0.y, p1.x, p1.y, duration_ms)

    @cached_property
    def _adb_info(self) -> dict[str, Any]:
        """Tasker 会重新包装控制器，使用实际连接的配置判断输入能力。"""
        try:
            info = self.ctrl.info
        except (AttributeError, KeyError, TypeError, RuntimeError, ValueError, OSError):
            return {}
        return info if isinstance(info, dict) and info.get("type") == "adb" else {}

    @cached_property
    def _ldplayer_fine_touch(self) -> bool:
        try:
            if self._adb_info["config"]["extras"]["ld"]["enable"] is not True:
                return False
        except (KeyError, TypeError):
            return False
        from maa.controller import MaaAdbInputMethodEnum as Input
        return self._adb_info.get("input_methods") in (Input.Maatouch, Input.MinitouchAndAdbKey)

    @cached_property
    def _adb_shell_only(self) -> bool:
        """原生 ADB 只支持整段滑动，跳过不支持的分段按下。"""
        if not self._adb_info:
            return False
        from maa.controller import MaaAdbInputMethodEnum as Input
        return self._adb_info.get("input_methods") == Input.AdbShell

    @cached_property
    def _emulator_extras_touch(self) -> bool:
        if not self._adb_info:
            return False
        from maa.controller import MaaAdbInputMethodEnum as Input
        return self._adb_info.get("input_methods") == Input.EmulatorExtras

    def _touch(self, stage: str, post: Callable[..., Any], *coords: int) -> Any:
        if self._ldplayer_fine_touch:
            error = LDPlayerTouchError
            message = f"雷电分段触控{stage}失败，请停止任务后切换触控方式或改用通用 ADB。"
        elif self._emulator_extras_touch or self._adb_shell_only:
            error = InputChannelError
            channel = "模拟器增强触控" if self._emulator_extras_touch else "原生 ADB 触控"
            message = f"{channel}{stage}失败，已暂停。请检查模拟器连接与当前画面，确认操作结果后再继续。"
        else:
            job = post(*coords)
            return job.wait() if job is not None and hasattr(job, "wait") else None
        try:
            job = post(*coords).wait()
            succeeded = job.succeeded
        except Exception as exc:
            raise error(message) from exc
        if succeeded is not True:
            raise error(message)
        return job

    def drag_with_hold(
        self,
        p0: PixelPoint,
        p1: PixelPoint,
        *,
        hold_start_ms: int = 110,
        move_ms: int = 360,
        hold_end_ms: int = 130,
        steps: int = 6,
        label: str = "",
        via: PixelPoint | None = None,
    ) -> None:
        """
        1:1 复刻原版 ActionCompiler 黄金三段式拖拽手感（按下停顿 → 平滑插值拖动 → 落点吸附停顿 → 松手）：
          - 彻底解决 Unity 引擎中普通 post_swipe 0ms 起手/0ms 松手导致的「抓不起干员」或「未吸附弹回整备区」问题；
          - 默认 steps=6 在保证拖拽丝滑的同时大幅降低 MuMu IPC 同步调用频次，防止模拟器掉帧卡顿；
          - 增强触控与雷电精细模式逐步核对结果。原生 ADB 只提交一次整段滑动。
        """
        self.history.append(
            RecordedGesture(
                "swipe",
                f"悬停拖拽 {label} ({p0.x},{p0.y})->({p1.x},{p1.y}) [{hold_start_ms}/{move_ms}/{hold_end_ms}ms]",
                (p0.x, p0.y, p1.x, p1.y, hold_start_ms + move_ms + hold_end_ms),
            )
        )
        if self.dry_run or self.ctrl is None:
            return
        self._check_input()
        strict = self._ldplayer_fine_touch or self._emulator_extras_touch
        has_fine_touch = (
            not self._adb_shell_only
            and hasattr(self.ctrl, "post_touch_down")
            and hasattr(self.ctrl, "post_touch_move")
            and hasattr(self.ctrl, "post_touch_up")
        )
        # 通用控制器可能只报告候选列表，保留按下作业失败时的兼容回退。
        if has_fine_touch and not strict:
            down = self.ctrl.post_touch_down(p0.x, p0.y)
            if down is not None and hasattr(down, "wait"):
                down.wait()
            if getattr(down, "succeeded", None) is False:
                has_fine_touch = False
                self._check_input()
        if not has_fine_touch:
            if self._ldplayer_fine_touch:
                raise LDPlayerTouchError("雷电分段触控接口不可用，请检查 MaaFramework 版本或改用通用 ADB。")
            if self._emulator_extras_touch:
                raise InputChannelError("模拟器增强触控接口不可用，请停止任务后改用原生 ADB。")
            self._touch("滑动", self.ctrl.post_swipe, p0.x, p0.y, p1.x, p1.y, max(120, move_ms))
            return

        completed = False
        try:
            # 即使按下作业未返回成功，设备也可能已收到按下，仍需尝试松手。
            if strict:
                self._touch("按下", self.ctrl.post_touch_down, p0.x, p0.y)
            if hold_start_ms > 0:
                time.sleep(hold_start_ms / 1000.0)
            n_steps = max(3, int(steps))
            if via is not None:
                half = max(2, n_steps // 2)
                tail = max(2, n_steps - half)
                waypoints = [
                    (int(round(p0.x + (via.x - p0.x) * (i / half))), int(round(p0.y + (via.y - p0.y) * (i / half))))
                    for i in range(1, half + 1)
                ] + [
                    (int(round(via.x + (p1.x - via.x) * (i / tail))), int(round(via.y + (p1.y - via.y) * (i / tail))))
                    for i in range(1, tail + 1)
                ]
                step_sleep = (move_ms / 1000.0) / len(waypoints) if move_ms > 0 else 0.0
                for idx_w, (cx, cy) in enumerate(waypoints):
                    started = time.monotonic() if self._ldplayer_fine_touch and step_sleep > 0 else None
                    self._check_input()
                    self._touch("移动", self.ctrl.post_touch_move, cx, cy)
                    delay = step_sleep if started is None else step_sleep - (time.monotonic() - started)
                    if delay > 0:
                        time.sleep(delay)
                    if idx_w == half - 1:
                        time.sleep(0.06)
            else:
                step_sleep = (move_ms / 1000.0) / n_steps if move_ms > 0 else 0.0
                for i in range(1, n_steps + 1):
                    t = i / n_steps
                    cx = int(round(p0.x + (p1.x - p0.x) * t))
                    cy = int(round(p0.y + (p1.y - p0.y) * t))
                    started = time.monotonic() if self._ldplayer_fine_touch and step_sleep > 0 else None
                    self._check_input()
                    self._touch("移动", self.ctrl.post_touch_move, cx, cy)
                    # 只扣除本步耗时，慢帧不挤占下一步，也不缩短首尾停顿。
                    delay = step_sleep if started is None else step_sleep - (time.monotonic() - started)
                    if delay > 0:
                        time.sleep(delay)
            if hold_end_ms > 0:
                time.sleep(hold_end_ms / 1000.0)
            completed = True
        finally:
            try:
                self._touch("抬起", self.ctrl.post_touch_up)
            except Exception:
                # 触控中断或人工接管时保留最初的异常。
                if strict and completed:
                    raise

    def deploy_and_aim_on_tile(
        self,
        origin: PixelPoint,
        target: PixelPoint,
        aim_end: PixelPoint,
        *,
        hold_start_ms: int = 110,
        move_ms: int = 360,
        hold_tile_ms: int = 140,
        between_ms: int = 300,
        aim_hold_start_ms: int = 80,
        aim_move_ms: int = 260,
        hold_end_ms: int = 100,
        drag_steps: int = 6,
        aim_steps: int = 5,
        label: str = "",
    ) -> None:
        """
        1:1 对齐明日方舟卫戍协议（ActionCompiler.cs）实机部署手感：
          1. 整备区按下停顿抓起 → 拖到 2.5D 透视目标格心 target → 悬停吸附 → 松手落格（弹出四方向轮盘！）；
          2. 等待 240ms 让四方向轮盘在模拟器高负载下也能完全展开，再从 target 原地按下（绝不找屏幕中心！）沿 2.5D 方向滑足 140–150px@720p 至 aim_end 松手锁朝向！
        """
        self.drag_with_hold(
            origin,
            target,
            hold_start_ms=hold_start_ms,
            move_ms=move_ms,
            hold_end_ms=hold_tile_ms,
            steps=drag_steps,
            label=f"落格:{label}",
        )
        self._sleep(between_ms)
        self.aim_on_tile(
            target,
            aim_end,
            hold_start_ms=aim_hold_start_ms,
            move_ms=aim_move_ms,
            hold_end_ms=hold_end_ms,
            steps=aim_steps,
            label=label,
        )

    def aim_on_tile(
        self,
        target: PixelPoint,
        aim_end: PixelPoint,
        *,
        hold_start_ms: int = 60,
        move_ms: int = 200,
        hold_end_ms: int = 90,
        steps: int = 5,
        label: str = "",
    ) -> None:
        """在目标格心原地起手沿 2.5D 方向滑出定朝向（也用于检测到仍停留在选朝向/拖拽至此售出态时的补滑脱困）。"""
        self.drag_with_hold(
            target,
            aim_end,
            hold_start_ms=hold_start_ms,
            move_ms=move_ms,
            hold_end_ms=hold_end_ms,
            steps=steps,
            label=f"原地定朝向:{label}",
        )

    def _can_use_hotkeys(self) -> bool:
        """ADB 模拟器控制器不接受 Windows VK 键码，仅在 dry_run 或非 ADB 控制器且键位可用时启用快捷键。"""
        if not self.prefer_hotkeys or not self._hotkeys_supported:
            return False
        if not self.dry_run and self._adb_info:
            self._hotkeys_supported = False
            return False
        return True

    def press_key(self, vk_code: int, key_name: str, label: str = "") -> bool:
        """
        发送原生键盘快捷键（保留 key_hold_ms 按压时长以降低吞键概率）。
        若当前控制器为 ADB 模拟器或不支持键盘通道（含 job.succeeded is False），
        置 `_hotkeys_supported = False` 并返回 False，以便上层无缝回退至纯触控。
        """
        if self.dry_run:
            self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code, self.timings.key_hold_ms)))
            return True
        if self.ctrl is None or not self._hotkeys_supported:
            return False
        if self._adb_info:
            self._hotkeys_supported = False
            return False

        self._check_input()
        try:
            if hasattr(self.ctrl, "post_key_down") and hasattr(self.ctrl, "post_key_up"):
                self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code, self.timings.key_hold_ms)))
                key_down_sent = False
                succeeded = True
                try:
                    j1 = self.ctrl.post_key_down(vk_code)
                    w1 = j1.wait() if (j1 is not None and hasattr(j1, "wait")) else j1
                    ok1 = getattr(w1, "succeeded", getattr(j1, "succeeded", None))
                    if ok1 is False:
                        self._hotkeys_supported = False
                        return False
                    key_down_sent = True
                    time.sleep(self.timings.key_hold_ms / 1000.0)
                finally:
                    if key_down_sent:
                        try:
                            j2 = self.ctrl.post_key_up(vk_code)
                            w2 = j2.wait() if (j2 is not None and hasattr(j2, "wait")) else j2
                            ok2 = getattr(w2, "succeeded", getattr(j2, "succeeded", None))
                            if ok2 is False:
                                succeeded = False
                        except Exception:
                            succeeded = False
                if not succeeded:
                    self._hotkeys_supported = False
                    return False
                return True
            if hasattr(self.ctrl, "post_click_key"):
                self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code,)))
                job = self.ctrl.post_click_key(vk_code)
                waited = job.wait() if (job is not None and hasattr(job, "wait")) else job
                ok = getattr(waited, "succeeded", getattr(job, "succeeded", None))
                if ok is False:
                    self._hotkeys_supported = False
                    return False
                return True
        except Exception:
            self._hotkeys_supported = False
            return False
        self._hotkeys_supported = False
        return False

    # ── 高阶卫戍动作 ────────────────────────────────────────────────────────────
    def ensure_shop_open(self, shop_expanded: bool) -> None:
        if not shop_expanded:
            self.click(self.geo.open_or_close_shop_btn(self.w, self.h, self.k), "展开商店")
            self._drawer_open_count += 1
            self._sleep(360)

    def ensure_shop_closed(self, shop_expanded: bool) -> None:
        if shop_expanded:
            self.click(self.geo.open_or_close_shop_btn(self.w, self.h, self.k), "收起商店")
            self._drawer_close_count += 1
            self._sleep(420)

    def select_shop_card(
        self,
        slot: int,
        *,
        shop_expanded: bool,
        card_name: str = "",
        tap_point: tuple[int, int] | None = None,
    ) -> PixelPoint | None:
        """只点一次。Win32 选卡作业失败时不能确定鼠标已松开，禁止接着移动或付款。"""
        self.ensure_shop_open(shop_expanded)
        pt = PixelPoint(*tap_point) if tap_point is not None else self.geo.shop_card_tap(slot, self.w, self.h, self.k)
        job = self.click(pt, f"选中卡位{slot}:{card_name}")
        if self.win32_seize and getattr(job, "succeeded", None) is not True:
            return None
        return pt

    @cached_property
    def win32_seize(self) -> bool:
        """Tasker 返回通用 Controller，ADB 也有 post_touch_move，必须核对实际通道。"""
        if self.dry_run or self.ctrl is None:
            return False
        try:
            info = self.ctrl.info
        except (AttributeError, RuntimeError, ValueError, OSError):
            return False
        if not isinstance(info, dict) or info.get("type") != "win32":
            return False
        from maa.controller import MaaWin32InputMethodEnum
        return info.get("mouse_method") == MaaWin32InputMethodEnum.Seize

    def move_cursor_off_shop(self) -> bool:
        """只移动 Win32 Seize 光标，不点击空白处，也不发送拖动手势。"""
        if not self.win32_seize:
            return False
        pt = self.geo.blank_dismiss_point(self.w, self.h)
        self._check_input()
        self.history.append(RecordedGesture("move", "移开选卡光标", (pt.x, pt.y)))
        try:
            # Seize 的独立 move 不按键。失败时绝不用点击或滑动代替。
            return bool(self.ctrl.post_touch_move(pt.x, pt.y).wait().succeeded)
        except (AttributeError, RuntimeError, ValueError, OSError):
            return False

    def buy_shop_card(
        self,
        slot: int,
        *,
        shop_expanded: bool,
        card_name: str = "",
        tap_point: tuple[int, int] | None = None,
        confirm_point: tuple[int, int] | None = None,
        confirm_wait_ms: int | None = None,
    ) -> None:
        """无视觉回调的动作序列。支持显式指定二次确认按钮坐标（默认退化为双击原位）。"""
        pt = self.select_shop_card(slot, shop_expanded=shop_expanded, card_name=card_name, tap_point=tap_point)
        if pt is None:
            return
        if self.win32_seize:
            # Match the OCR purchase path. Leaving the cursor over the selected
            # card can keep a detail panel open across the following deploy.
            self.move_cursor_off_shop()
        wait_ms = (
            int(confirm_wait_ms)
            if confirm_wait_ms is not None
            else (max(self.timings.double_click_interval_ms, 180) if confirm_point is not None else self.timings.double_click_interval_ms)
        )
        self._sleep(wait_ms)
        c_pt = PixelPoint(*confirm_point) if confirm_point is not None else pt
        self.click(c_pt, f"确认购买卡位{slot}:{card_name}")
        self._sleep(self.timings.post_buy_wait_ms)

    def upgrade_shop(
        self,
        *,
        shop_expanded: bool,
        upgrade_center: tuple[int, int] | None = None,
        already_pending: bool = False,
    ) -> None:
        self.ensure_shop_open(shop_expanded)
        pt = PixelPoint(*upgrade_center) if upgrade_center is not None else self.geo.upgrade_btn_fallback(self.w, self.h, self.k)
        # 对齐原版 ActionCompiler：未弹出确认时先点卡中弹起「确认升级」，等 420ms 后再点确认；若已在确认态则只需点 1 下！
        if already_pending:
            self.click(pt, "直接确认升级商店")
            self._sleep(450)
            return
        self.click(pt, "选中升级卡")
        self._sleep(420)
        self.click(pt, "确认升级商店")
        self._sleep(450)

    def refresh_shop(self, *, shop_expanded: bool, button_center: tuple[int, int] | None = None) -> None:
        self.ensure_shop_open(shop_expanded)
        if self.prefer_hotkeys and self.press_key(VK_D, "D", "快捷键刷新商店"):
            self._sleep(self.timings.post_refresh_wait_ms)
            return
        pt = PixelPoint(*button_center) if button_center else self.geo.refresh_btn(self.w, self.h, self.k)
        self.click(pt, "刷新商店")
        self._sleep(self.timings.post_refresh_wait_ms)

    def toggle_freeze(self, *, shop_expanded: bool, button_center: tuple[int, int] | None = None) -> None:
        self.ensure_shop_open(shop_expanded)
        if self.prefer_hotkeys and self.press_key(VK_F, "F", "快捷键冻结/解冻商店"):
            self._sleep(220)
            return
        pt = PixelPoint(*button_center) if button_center else self.geo.freeze_btn(self.w, self.h, self.k)
        self.click(pt, "切换冻结")
        self._sleep(220)

    @_board_drag
    def _sell_bench_once(
        self,
        bench_idx: int,
        *,
        shop_expanded: bool,
        target_point: PixelPoint | None = None,
    ) -> tuple[bool, bool]:
        """执行单次整备区卖出；返回 (是否走快捷键路径, 执行时的商店展开态)。"""
        origin = target_point or self.geo.bench_slot_point(bench_idx, self.w, self.h, shop_expanded=shop_expanded, k=self.k)
        if self._can_use_hotkeys():
            self.click(origin, f"选中待售整备区#{bench_idx}")
            self._sleep(self.timings.sell_click_wait_ms)
            if self.press_key(VK_X, "X", f"快捷键卖出整备区#{bench_idx}"):
                self._sleep(self.timings.post_sell_wait_ms)
                return True, shop_expanded
            # 控制器不支持键盘，立刻降级回原版三段悬停拖拽出售
            drop = self.geo.sell_drop_zone(self.w, self.h, self.k)
            self.drag_with_hold(
                origin,
                drop,
                hold_start_ms=100,
                move_ms=320,
                hold_end_ms=110,
                steps=6,
                label=f"拖拽卖出整备区#{bench_idx}",
            )
            self._sleep(self.timings.post_sell_wait_ms)
            return False, shop_expanded

        drop = self.geo.sell_drop_zone(self.w, self.h, self.k)
        self.drag_with_hold(
            origin,
            drop,
            hold_start_ms=110,
            move_ms=340,
            hold_end_ms=120,
            steps=12,
            label=f"拖拽卖出整备区#{bench_idx}",
        )
        self._sleep(self.timings.post_sell_wait_ms)
        return False, shop_expanded

    def sell_bench_unit(
        self,
        bench_idx: int,
        *,
        shop_expanded: bool,
        target_point: PixelPoint | None = None,
        check_hand_full_fn: Callable[[], bool] | None = None,
    ) -> None:
        """
        卖出整备区干员：
          - 优先采用 MaaAutoReverse 极速方案：单击选中干员 → 等待焦点稳定 → 按 X 键卖出
            （若传入 check_hand_full_fn，仅在商店处于展开态或 drag_view 恢复展开后执行复核，
            避免收店镜头下误跑展开态 vision.is_hand_full；仍满手牌时自动最多重试 max_sell_retries 次）；
          - 若未启用快捷键或控制器不支持键盘，自动无缝降级为拖拽至出售区。
        """
        effective_check = check_hand_full_fn if shop_expanded else None
        retries = max(1, self.timings.max_sell_retries) if (effective_check is not None and self._can_use_hotkeys()) else 1
        for _ in range(retries):
            opens_before = self._drawer_open_count
            used_hotkey, body_expanded = self._sell_bench_once(
                bench_idx,
                shop_expanded=shop_expanded,
                target_point=target_point,
            )
            if not used_hotkey or effective_check is None:
                return
            # 仅当本次操作在展开态执行，或 drag_view 退出时已恢复展开商店，才调用展开态满手牌检测
            shop_is_expanded_now = body_expanded or (self._drawer_open_count > opens_before)
            if not shop_is_expanded_now or not effective_check():
                return

    def buy_and_sell_card(
        self,
        slot: int,
        *,
        shop_expanded: bool,
        vision: Any,
        capture_fn: Callable[[], Any],
        card_name: str = "",
    ) -> dict[str, Any]:
        """
        一键高速倒转（先买后卖，完整融合 MaaAutoReverse engine._perform_buy_sell 闭环）：
          1. 买前截取商店与整备区基准帧；
          2. 极速双连击买卡并等待动画落地；
          3. 用 cv2.meanStdDev（RGB 均值+方差偏移）自动锁定刚进手牌的新干员精确落位；
          4. 单击选中 + 按 X 键极速套现（带满手牌漏键 3 次自动重试与置灰假刷新拦截）！
        """
        from .vision import ShopChangeDetector

        frame_before = capture_fn()
        shop_before = vision.crop_shop_display(frame_before, self.k)

        self.buy_shop_card(slot, shop_expanded=shop_expanded, card_name=card_name)
        frame_after_buy = capture_fn()
        shop_after_buy = vision.crop_shop_display(frame_after_buy, self.k)
        hand_full_after_buy = vision.is_hand_full(frame_after_buy, self.k)

        refreshed_buy, _, _ = ShopChangeDetector.eval_shop_refresh(
            shop_before,
            shop_after_buy,
            excluded_slot=slot,
        )
        # 拦截满手牌导致商店整栏置灰触发的假刷新
        if hand_full_after_buy and refreshed_buy:
            refreshed_buy = False

        located = vision.find_hand_change_slot(frame_before, frame_after_buy, k=self.k)
        if located is None:
            return {
                "sold": False,
                "located_slot": None,
                "shop_refreshed": refreshed_buy,
                "hand_full": hand_full_after_buy,
            }

        hand_slot, hand_pt = located
        self.sell_bench_unit(
            hand_slot,
            shop_expanded=True,
            target_point=hand_pt,
            check_hand_full_fn=lambda: vision.is_hand_full(capture_fn(), self.k),
        )
        frame_after_sell = capture_fn()
        hand_full_after_sell = vision.is_hand_full(frame_after_sell, self.k)
        shop_after_sell = vision.crop_shop_display(frame_after_sell, self.k)
        baseline_shop = shop_before if hand_full_after_buy else shop_after_buy
        refreshed_sell, _, _ = ShopChangeDetector.eval_shop_refresh(
            baseline_shop,
            shop_after_sell,
            excluded_slot=slot,
        )
        if hand_full_after_sell and refreshed_sell:
            refreshed_sell = False

        return {
            "sold": True,
            "located_slot": hand_slot,
            "shop_refreshed": refreshed_buy or refreshed_sell,
            "hand_full": hand_full_after_sell,
        }

    @_board_drag
    def equip_to_board_cell(self, eq_idx: int, to_col: int, to_row: int, *, shop_expanded: bool) -> None:
        origin = self.geo.equip_slot_point(eq_idx, self.w, self.h, shop_expanded=shop_expanded)
        target = self.geo.deploy_drag_target(to_col, to_row, self.w, self.h, shop_expanded=shop_expanded)
        self.drag_with_hold(
            origin,
            target,
            hold_start_ms=100,
            move_ms=340,
            hold_end_ms=130,
            steps=6,
            label=f"装备#{eq_idx}->({to_col},{to_row})",
        )
        self._sleep(240)

    @_board_drag
    def equip_to_pixel(self, eq_idx: int, target_pt: PixelPoint, *, shop_expanded: bool) -> None:
        """将第 4 行指定装备槽直接拖放到屏幕像素坐标（用于前端预览图「点图穿装」手动纠正）。"""
        origin = self.geo.equip_slot_point(eq_idx, self.w, self.h, shop_expanded=shop_expanded)
        self.drag_with_hold(
            origin,
            target_pt,
            hold_start_ms=100,
            move_ms=340,
            hold_end_ms=130,
            steps=6,
            label=f"手动点图穿装#{eq_idx}->({target_pt.x},{target_pt.y})",
        )
        self._sleep(240)

    @_board_drag
    def deploy_from_bench(
        self,
        bench_idx: int,
        to_col: int,
        to_row: int,
        facing: str,
        *,
        shop_expanded: bool,
        unit_name: str = "",
        grip: PixelPoint | None = None,
    ) -> None:
        origin = grip or self.geo.bench_slot_point(bench_idx, self.w, self.h, shop_expanded=shop_expanded, k=self.k)
        target = self.geo.deploy_drag_target(to_col, to_row, self.w, self.h, shop_expanded=shop_expanded)
        _p0, aim_end = self.geo.facing_aim_segment(to_col, to_row, facing, self.w, self.h)
        # 严格对齐明日方舟卫戍协议两段式落格定朝向：先拖到 2.5D 目标格松手落格，再原地顺势沿 2.5D 方向滑出锁朝向！
        self.deploy_and_aim_on_tile(
            origin,
            target,
            aim_end,
            label=f"部署{unit_name}整备#{bench_idx}->({to_col},{to_row})朝向{facing}",
        )
        self._sleep(240)

    @_board_drag
    def recall_from_board(
        self,
        from_col: int,
        from_row: int,
        to_bench_idx: int,
        *,
        shop_expanded: bool,
        unit_name: str = "",
    ) -> None:
        """将棋盘上的弱势干员撤回整备区空位（支持展开态自动切换 collapsed 镜头落点）。"""
        origin = self.geo.board_cell_point(
            from_col,
            from_row,
            self.w,
            self.h,
            shop_expanded=shop_expanded,
            is_drag_start=True,
        )
        target = self.geo.recall_bench_drop_point(to_bench_idx, self.w, self.h)
        self.drag_with_hold(
            origin,
            target,
            hold_start_ms=100,
            move_ms=340,
            hold_end_ms=120,
            steps=6,
            label=f"撤回{unit_name}({from_col},{from_row})->整备#{to_bench_idx}",
        )
        self._sleep(260)

    @_board_drag
    def move_board_unit(
        self,
        from_col: int,
        from_row: int,
        to_col: int,
        to_row: int,
        *,
        shop_expanded: bool,
        unit_name: str = "",
    ) -> None:
        """首领回合前压：把棋盘上已部署干员拖到新格（落点用 collapsed 镜头格心；若弹出选朝向由调用方补滑）。"""
        origin = self.geo.board_cell_point(
            from_col,
            from_row,
            self.w,
            self.h,
            shop_expanded=shop_expanded,
            is_drag_start=True,
        )
        target = self.geo.deploy_drag_target(to_col, to_row, self.w, self.h, shop_expanded=shop_expanded)
        via = None
        dist = ((target.x - origin.x) ** 2 + (target.y - origin.y) ** 2) ** 0.5
        if (shop_expanded or (from_col == to_col and from_row == to_row)) and dist < max(36.0, self.h * 0.06):
            # 展开态 (col, row) 与收起态 (col, row-1) 像素几乎重合（如首领战 (2,1)->(2,0) 仅 2px），
            # 直接插值达不到 Unity 拖拽阈值、不会收起商店而误触详情栏。先绕行触发拖拽收起商店，再落回目标格心。
            if self._adb_shell_only:
                # 原生 ADB 一次只能直滑。用两种镜头下各自的格距，向相反方向各偏移至多
                # 1/4 格。两端仍在原格和目标格的中间一半内，镜像、缩放和校准同样适用。
                def pitch(col, row, expanded, pt, start):
                    adjacent = self.geo.board_cell_point(
                        col + (1 if col < 6 else -1), row, self.w, self.h,
                        shop_expanded=expanded, is_drag_start=start,
                    )
                    return abs(adjacent.x - pt.x)

                a = pitch(from_col, from_row, shop_expanded, origin, True)
                b = pitch(to_col, to_row, False, target, False)
                dx = target.x - origin.x
                shift = max(0.0, 0.25 - abs(dx) / max(1, a + b))
                direction = 1 if dx >= 0 else -1
                origin = PixelPoint(origin.x - direction * round(a * shift), origin.y)
                target = PixelPoint(target.x + direction * round(b * shift), target.y)
            else:
                detour_dy = max(48, int(round(self.h * 0.09)))
                via_y = origin.y - detour_dy if origin.y - detour_dy >= int(self.h * 0.14) else origin.y + detour_dy
                via = PixelPoint(origin.x, via_y)
        self.drag_with_hold(
            origin,
            target,
            hold_start_ms=110,
            move_ms=360,
            hold_end_ms=130,
            steps=8,
            label=f"前压移动{unit_name}({from_col},{from_row})->({to_col},{to_row})",
            via=via,
        )
        self._sleep(260)

    def reposition_board_unit(
        self,
        from_col: int,
        from_row: int,
        to_col: int,
        to_row: int,
        facing: str,
        *,
        shop_expanded: bool,
        unit_name: str = "",
    ) -> None:
        """棋盘换格或原地改朝向：先带绕行拖至目标格心弹出四方向轮盘，再原地沿 2.5D 方向滑出锁定朝向。"""
        self.move_board_unit(
            from_col,
            from_row,
            to_col,
            to_row,
            shop_expanded=shop_expanded,
            unit_name=unit_name,
        )
        target, aim_end = self.geo.facing_aim_segment(to_col, to_row, facing, self.w, self.h)
        self.aim_on_tile(
            target,
            aim_end,
            label=f"换位定朝向:{unit_name}({to_col},{to_row})->{facing}",
        )
        self._sleep(240)

    @_board_drag
    def sell_board_unit(
        self,
        from_col: int,
        from_row: int,
        *,
        shop_expanded: bool,
        unit_name: str = "",
    ) -> None:
        """
        直接卖出场上弱势干员腾出部署位：
          - 优先使用快捷键方案：单击选中场上干员 → 等待焦点稳定 → 按 X 键秒卖；
          - 若未启用快捷键或控制器不支持键盘，自动无缝降级为拖拽至右下出售区。
        """
        origin = self.geo.board_cell_point(
            from_col,
            from_row,
            self.w,
            self.h,
            shop_expanded=shop_expanded,
            is_drag_start=True,
        )
        if self._can_use_hotkeys():
            self.click(origin, f"选中待售场上{unit_name}({from_col},{from_row})")
            self._sleep(self.timings.sell_click_wait_ms)
            if self.press_key(VK_X, "X", f"快捷键卖出场上{unit_name}({from_col},{from_row})"):
                self._sleep(self.timings.post_sell_wait_ms)
                return
        drop = self.geo.sell_drop_zone(self.w, self.h, self.k)
        self.drag_with_hold(
            origin,
            drop,
            hold_start_ms=120,
            move_ms=340,
            hold_end_ms=120,
            steps=12,
            label=f"售出场上{unit_name}({from_col},{from_row})",
        )
        self._sleep(self.timings.post_sell_wait_ms)

    def click_ready(self) -> None:
        self.click(self.geo.ready_btn(self.w, self.h, self.k), "点击准备就绪")
        self._sleep(600)

    def use_active_strategy(
        self,
        *,
        confirm_point: tuple[int, int] | None = None,
        label: str = "打包速递(拜松)",
    ) -> PixelPoint:
        """点击休整期右上角主动策略圆形图标（如拜松『打包速递』）；若弹出二次确认按钮则一并点击确认。"""
        pt = self.geo.active_strategy_btn(self.w, self.h, self.k)
        self.click(pt, f"点击主动策略:{label}")
        self._sleep(380)
        if confirm_point is not None:
            self.click(PixelPoint(*confirm_point), f"确认主动策略:{label}")
            self._sleep(420)
        return pt

    def dismiss_detail(self) -> None:
        self.click(self.geo.blank_dismiss_point(self.w, self.h), "点击空白关闭详情")
        self._sleep(200)

    EMPTY_BOARD_TAP_CANDIDATES: tuple[tuple[int, int], ...] = (
        (4, 0),
        (5, 0),
        (3, 0),
        (4, 1),
        (5, 1),
        (2, 0),
        (3, 1),
    )

    def dismiss_detail_safe(
        self,
        occupied_cells: Iterable[tuple[int, int]] | set[tuple[int, int]] | None = None,
        geo: StrongholdGeometry | None = None,
        *,
        shop_expanded: bool = False,
    ) -> PixelPoint:
        """
        安全关闭详情栏（对齐 ActionCompiler.EmptyBoardTap）：
          - 依次尝试上排 7 个空闲棋盘格，跳过已被干员占用的格位，并校验落点处于安全区域
            0.42 <= nx <= 0.78 且 0.16 <= ny <= 0.55（避开左栏详情区/右侧按钮/底部商店）；
          - 若候选格全部被占用或投影不可用，则兜底点击 blank_dismiss_point。
        """
        eff_geo = geo or self.geo
        occ_set: set[tuple[int, int]] = set()
        if occupied_cells is not None:
            for cell in occupied_cells:
                if len(cell) >= 2:
                    occ_set.add((int(cell[0]), int(cell[1])))

        chosen_pt: PixelPoint | None = None
        if hasattr(eff_geo, "board_cell_point"):
            vx, vy, vw, vh = eff_geo.resolve_viewport(self.w, self.h)
            for col, row in self.EMPTY_BOARD_TAP_CANDIDATES:
                if (col, row) in occ_set:
                    continue
                pt = eff_geo.board_cell_point(col, row, self.w, self.h, shop_expanded=shop_expanded)
                nx, ny = (pt.x - vx) / vw, (pt.y - vy) / vh
                if 0.42 <= nx <= 0.78 and 0.16 <= ny <= 0.55:
                    chosen_pt = pt
                    break

        if chosen_pt is None:
            chosen_pt = eff_geo.blank_dismiss_point(self.w, self.h)

        self.click(chosen_pt, "安全点击空白关闭详情")
        self._sleep(220)
        return chosen_pt
