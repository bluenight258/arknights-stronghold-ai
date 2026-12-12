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
from typing import Any, Callable, Iterable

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


@dataclass(frozen=True)
class RecordedGesture:
    kind: str  # "click" | "swipe" | "key" | "wait"
    detail: str
    coords: tuple[int, ...] = ()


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
        self.geo = geometry
        self.w = width
        self.h = height
        self.dry_run = dry_run
        self.k = ui_scale
        self.prefer_hotkeys = prefer_hotkeys
        self._hotkeys_supported: bool = True
        self.timings = timings or ActionTimings()
        self.history: list[RecordedGesture] = []

    def _check_input(self) -> None:
        if not self.dry_run and self.before_input is not None:
            self.before_input()

    def _sleep(self, ms: int) -> None:
        self.history.append(RecordedGesture("wait", f"等待 {ms}ms", (ms,)))
        if not self.dry_run and ms > 0:
            time.sleep(ms / 1000.0)

    def click(self, pt: PixelPoint, label: str = "") -> None:
        self.history.append(RecordedGesture("click", f"点击 {label} ({pt.x}, {pt.y})", (pt.x, pt.y)))
        if self.dry_run or self.ctrl is None:
            return
        self._check_input()
        job = self.ctrl.post_click(pt.x, pt.y)
        if job is not None and hasattr(job, "wait"):
            job.wait()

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
        job = self.ctrl.post_swipe(p0.x, p0.y, p1.x, p1.y, duration_ms)
        if job is not None and hasattr(job, "wait"):
            job.wait()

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
    ) -> None:
        """
        1:1 复刻原版 ActionCompiler 黄金三段式拖拽手感（按下停顿 → 平滑插值拖动 → 落点吸附停顿 → 松手）：
          - 彻底解决 Unity 引擎中普通 post_swipe 0ms 起手/0ms 松手导致的「抓不起干员」或「未吸附弹回整备区」问题；
          - 默认 steps=6 在保证拖拽丝滑的同时大幅降低 MuMu IPC 同步调用频次，防止模拟器掉帧卡顿；
          - 若控制器不支持分段触控（如单测 mock），自动无缝回退至 post_swipe。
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
        has_fine_touch = (
            hasattr(self.ctrl, "post_touch_down")
            and hasattr(self.ctrl, "post_touch_move")
            and hasattr(self.ctrl, "post_touch_up")
        )
        if not has_fine_touch:
            job = self.ctrl.post_swipe(p0.x, p0.y, p1.x, p1.y, max(120, move_ms))
            if job is not None and hasattr(job, "wait"):
                job.wait()
            return

        def _wait(j: Any) -> None:
            if j is not None and hasattr(j, "wait"):
                j.wait()

        touched_down = False
        try:
            _wait(self.ctrl.post_touch_down(p0.x, p0.y))
            touched_down = True
            if hold_start_ms > 0:
                time.sleep(hold_start_ms / 1000.0)
            n_steps = max(3, int(steps))
            step_sleep = (move_ms / 1000.0) / n_steps if move_ms > 0 else 0.0
            for i in range(1, n_steps + 1):
                t = i / n_steps
                cx = int(round(p0.x + (p1.x - p0.x) * t))
                cy = int(round(p0.y + (p1.y - p0.y) * t))
                self._check_input()
                _wait(self.ctrl.post_touch_move(cx, cy))
                if step_sleep > 0:
                    time.sleep(step_sleep)
            if hold_end_ms > 0:
                time.sleep(hold_end_ms / 1000.0)
        finally:
            if touched_down:
                try:
                    _wait(self.ctrl.post_touch_up())
                except Exception:
                    pass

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

    def press_key(self, vk_code: int, key_name: str, label: str = "") -> bool:
        """
        发送原生键盘快捷键（保留 key_hold_ms 按压时长以降低吞键概率）。
        若当前控制器不支持键盘通道，返回 False 以便上层无缝回退至纯触控。
        """
        if self.dry_run:
            self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code, self.timings.key_hold_ms)))
            return True
        if self.ctrl is None or not self._hotkeys_supported:
            return False

        self._check_input()
        try:
            if hasattr(self.ctrl, "post_key_down") and hasattr(self.ctrl, "post_key_up"):
                self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code, self.timings.key_hold_ms)))
                key_down_sent = False
                try:
                    j1 = self.ctrl.post_key_down(vk_code)
                    if j1 is not None and hasattr(j1, "wait"):
                        j1.wait()
                    key_down_sent = True
                    time.sleep(self.timings.key_hold_ms / 1000.0)
                finally:
                    if key_down_sent:
                        try:
                            j2 = self.ctrl.post_key_up(vk_code)
                            if j2 is not None and hasattr(j2, "wait"):
                                j2.wait()
                        except Exception:
                            pass
                return True
            if hasattr(self.ctrl, "post_click_key"):
                self.history.append(RecordedGesture("key", f"按键[{key_name}] {label}", (vk_code,)))
                job = self.ctrl.post_click_key(vk_code)
                if job is not None and hasattr(job, "wait"):
                    job.wait()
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
            self._sleep(360)

    def buy_shop_card(
        self,
        slot: int,
        *,
        shop_expanded: bool,
        card_name: str = "",
        tap_point: tuple[int, int] | None = None,
    ) -> None:
        self.ensure_shop_open(shop_expanded)
        pt = PixelPoint(*tap_point) if tap_point is not None else self.geo.shop_card_tap(slot, self.w, self.h, self.k)
        # 高速双连击买卡（第一次选中，间隔 double_click_interval_ms 后第二次确认购买）
        self.click(pt, f"选中卡位{slot}:{card_name}")
        self._sleep(self.timings.double_click_interval_ms)
        self.click(pt, f"确认购买卡位{slot}:{card_name}")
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

    def refresh_shop(self, *, shop_expanded: bool) -> None:
        self.ensure_shop_open(shop_expanded)
        if self.prefer_hotkeys and self.press_key(VK_D, "D", "快捷键刷新商店"):
            self._sleep(self.timings.post_refresh_wait_ms)
            return
        self.click(self.geo.refresh_btn(self.w, self.h, self.k), "刷新商店")
        self._sleep(self.timings.post_refresh_wait_ms)

    def toggle_freeze(self, *, shop_expanded: bool) -> None:
        self.ensure_shop_open(shop_expanded)
        if self.prefer_hotkeys and self.press_key(VK_F, "F", "快捷键冻结/解冻商店"):
            self._sleep(220)
            return
        self.click(self.geo.freeze_btn(self.w, self.h, self.k), "切换冻结")
        self._sleep(220)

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
            （若传入 check_hand_full_fn 且卖出后仍满手牌，自动最多重试 max_sell_retries 次防止漏键）；
          - 若未启用快捷键或控制器不支持键盘，自动无缝降级为拖拽至出售区。
        """
        origin = target_point or self.geo.bench_slot_point(bench_idx, self.w, self.h, shop_expanded=shop_expanded, k=self.k)
        if self.prefer_hotkeys and self._hotkeys_supported:
            retries = max(1, self.timings.max_sell_retries) if check_hand_full_fn is not None else 1
            for _ in range(retries):
                self.click(origin, f"选中待售整备区#{bench_idx}")
                self._sleep(self.timings.sell_click_wait_ms)
                if not self.press_key(VK_X, "X", f"快捷键卖出整备区#{bench_idx}"):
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
                    return
                self._sleep(self.timings.post_sell_wait_ms)
                if check_hand_full_fn is None or not check_hand_full_fn():
                    return
            return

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

    def deploy_from_bench(
        self,
        bench_idx: int,
        to_col: int,
        to_row: int,
        facing: str,
        *,
        shop_expanded: bool,
        unit_name: str = "",
    ) -> None:
        origin = self.geo.bench_slot_point(bench_idx, self.w, self.h, shop_expanded=shop_expanded, k=self.k)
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
        self.drag_with_hold(
            origin,
            target,
            hold_start_ms=110,
            move_ms=360,
            hold_end_ms=130,
            steps=8,
            label=f"前压移动{unit_name}({from_col},{from_row})->({to_col},{to_row})",
        )
        self._sleep(260)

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
        if self.prefer_hotkeys and self._hotkeys_supported:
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
        cam = getattr(eff_geo, "expanded" if shop_expanded else "collapsed", None)
        if cam is not None and hasattr(cam, "project_norm"):
            for col, row in self.EMPTY_BOARD_TAP_CANDIDATES:
                if (col, row) in occ_set:
                    continue
                nx, ny = cam.project_norm(col + 0.5, row + 0.5)
                if 0.42 <= nx <= 0.78 and 0.16 <= ny <= 0.55:
                    chosen_pt = PixelPoint(int(round(nx * self.w)), int(round(ny * self.h)))
                    break

        if chosen_pt is None:
            chosen_pt = eff_geo.blank_dismiss_point(self.w, self.h)

        self.click(chosen_pt, "安全点击空白关闭详情")
        self._sleep(220)
        return chosen_pt
