"""Wait for the actual shop drawer before using a different set of drag coordinates."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

from .actions import AutoInputStopped


def wait_for_drawer(
    sample: Callable[[], bool | None],
    wait: Callable[[], None],
    *,
    expanded: bool,
    attempts: int = 6,
) -> bool:
    """A single animation frame, a covered panel or a failed grab cannot change the camera."""
    previous = False
    for i in range(attempts):
        if i:
            wait()
        current = sample() is expanded
        if previous and current:
            return True
        previous = current
    return False


class OcrDragShop:
    """Use closed-camera coordinates for one drag, then let OCR compare like views."""

    def __init__(self, owner, context, state):
        self.owner = owner
        self.context = context
        self.turn = owner._state_round_token(state)
        self.promo = state.in_promo_pick

    def _check(self, actor):
        actor._check_input()
        if self.owner.read_manual_control().get("pending_commands"):
            raise AutoInputStopped("收到人工指令，取消商店切换和拖动")

    def _sample(self, actor, *, before: bool, verify: bool = False) -> bool | None:
        self._check(actor)
        job = actor.ctrl.post_screencap().wait()
        image = job.get() if getattr(job, "succeeded", True) else None
        if (image is None or not getattr(image, "size", 0)
                or image.shape[:2] != (actor.h, actor.w)):
            return None
        vis = self.owner.vision
        if vis.has_detail_panel(image):
            return None
        ready, expanded = vis.is_rest_ui_ready_fast(image, k=actor.k)
        if (before and ready and self.turn in (14, 15, "?")
                and getattr(self.owner, "_play_mode", None) == "coop"
                and hasattr(vis.geo, "confirm_boss_rest_camera")):
            vis.geo.confirm_boss_rest_camera(image, shop_expanded=expanded)
        free_cards = before and vis._has_free_pick_prices(image)
        if free_cards and not self.promo:
            raise AutoInputStopped("出现免费选择，取消原拖动，重新识别奖励")
        if not verify and ready:
            return expanded
        with vis.same_frame_ocr(self.context, image):
            phase = vis.read_state(self.context, image, read_shop=False, controls_only=True,
                                   k=actor.k, preserve_camera=True)
            turn = self.owner._state_round_token(phase)
            if phase.is_battle or phase.is_ready or (turn is not None and turn != self.turn):
                raise AutoInputStopped("拖动时已离开原休整回合，停止切换商店")
            if not phase.is_rest_phase or turn is None or self.turn is None:
                return None
            if before and phase.in_promo_pick and not self.promo:
                raise AutoInputStopped("出现免费选择，取消原拖动，重新识别奖励")
            label = vis.shop_toggle_expanded(self.context, image)
            if label is None or (ready and expanded != label):
                return None
            if before and self.promo and label and not (phase.in_promo_pick or free_cards):
                raise AutoInputStopped("免费选择已变化，取消原腾位操作")
            # The arrow and replacement dialog are only possible after a gesture.
            # If the HUD was dimmed, check them before any input as well.
            if (not before or not ready) and (
                vis.has_facing_prompt(self.context, image, include_sell=True)
                or vis.read_equip_replace_cancel(self.context, image) is not None
            ):
                return None
            return label

    @contextmanager
    def __call__(self, actor, expanded: bool):
        def wait():
            actor._sleep(90)

        initial = self._sample(actor, before=True, verify=True)
        if initial is None:
            raise AutoInputStopped("拖动前未确认商店开合，等待重新识别")
        if initial:
            self._check(actor)
            actor.ensure_shop_closed(True)
            if (not wait_for_drawer(lambda: self._sample(actor, before=True), wait, expanded=False)
                    or self._sample(actor, before=True, verify=True) is not False):
                raise AutoInputStopped("商店收起未确认，未拖动")
        self._check(actor)
        yield False
        # No unconditional toggle in finally: an interrupted touch, a new turn or an
        # overlay must never receive the following click. Deployment and replacement
        # dialogs have dedicated recovery paths when the toggle is unavailable.
        if not expanded:
            return
        if self.promo:
            # The first post-sale frame can still show the sell overlay or
            # drawer animation. Only an explicitly closed drawer may be opened.
            for _ in range(4):
                wait()
                current = self._sample(actor, before=False, verify=True)
                if current is True:
                    return
                if current is False:
                    break
            else:
                raise AutoInputStopped("晋升腾位后未确认商店开合，不重复出售")
        elif self._sample(actor, before=False) is not False:
            return
        wait()
        if self._sample(actor, before=False, verify=True) is not False:
            return
        self._check(actor)
        actor.ensure_shop_open(False)
        if not wait_for_drawer(lambda: self._sample(actor, before=False), wait, expanded=True):
            raise AutoInputStopped("拖动后商店展开未确认，重新读取画面")
