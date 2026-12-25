"""专项回归测试套件：覆盖 fix-vision-geo 负责的全部 13 项视觉/几何/ROI/触控/联机 Bug 修复。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
for _p in (str(ROOT), str(WORKSPACE / "stronghold_rl_ai")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import classic_shop  # noqa: E402
from agent.actions import ActionTimings, NativeMaaActions, VK_D, VK_F, VK_X  # noqa: E402
from agent.coop_support import (  # noqa: E402
    _check_coop_top_right_turn_teal,
    cluster_coop_reward_options,
    coop_option_spatial_key,
    is_coop_inline_confirm,
    is_coop_option_excluded,
    match_coop_reward_option,
)
from agent.drag_shop import OcrDragShop  # noqa: E402
from agent.geometry import BoardSampling, PixelPoint, PixelRect, StrongholdGeometry  # noqa: E402
from agent.onnx_brain import resolve_data_dir  # noqa: E402
from agent.roi_store import normalize_and_validate_roi_config  # noqa: E402
from agent.vision import (  # noqa: E402
    CardNameMatcher,
    OcrBox,
    RewardOptionReading,
    StrongholdVision,
    _clean_text,
)


def _draw_left_boss_bar(img: np.ndarray, vx: int = 0, vy: int = 0, vw: int | None = None, vh: int | None = None) -> None:
    """绘制联机首领战左侧红血条，使 update_viewport_from_image 判定为镜像棋盘。"""
    h, w = img.shape[:2]
    vw = w if vw is None else vw
    vh = h if vh is None else vh
    x0 = vx + int(vw * 0.08)
    x1 = vx + int(vw * 0.24)
    y0 = vy + int(vh * 0.42)
    y1 = y0 + max(4, int(round(6.0 * vh / 720.0)))
    img[y0:y1, x0:x1] = (20, 20, 220)


def _make_mirrored_board_image_from_ref(
    data_dir: Path,
    map_id: str,
    *,
    width: int = 1280,
    height: int = 720,
    shop_expanded: bool = True,
) -> np.ndarray:
    """用官方 garrison_board_refs.json 渲染联机右侧镜像首领图（含左侧 Boss 红血条）。"""
    refs_doc = json.loads((data_dir / "garrison_board_refs.json").read_text(encoding="utf-8"))
    cam = "expanded" if shop_expanded else "collapsed"
    cam_corners = refs_doc["cameras"][cam]
    src = np.array([p[0] for p in cam_corners], dtype=np.float32)
    dst = np.array([p[1] for p in cam_corners], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    ref_list = refs_doc["maps"][map_id][cam]

    img = np.full((height, width, 3), (45, 50, 58), dtype=np.uint8)
    pts: list[list[float]] = []
    for r in range(5):
        for c in range(-1, 8):
            for ox, oy in ((0.32, 0.72), (0.72, 0.32)):
                # 镜像棋盘世界坐标：x' = 4.0 - x
                pts.append([4.0 - (c + ox), r + oy])
    proj = cv2.perspectiveTransform(np.array([pts], dtype=np.float32), M)[0]
    rad = max(12, int(width * 0.018))
    for (nx, ny), rgb in zip(proj, ref_list):
        cx, cy = int(round(nx * width)), int(round(ny * height))
        bgr = (int(round(rgb[2])), int(round(rgb[1])), int(round(rgb[0])))
        cv2.circle(img, (cx, cy), rad, bgr, -1)
    _draw_left_boss_bar(img)
    return img


def _spatial_ocr(all_boxes: list[OcrBox]):
    """仅返回中心点落在请求 ROI 内的 OCR 框，模拟真实裁框 OCR 行为。"""
    def _fn(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        return [
            b for b in all_boxes
            if rect.x <= b.cx < rect.x + rect.w and rect.y <= b.cy < rect.y + rect.h
        ]
    return _fn


# =============================================================================
# 1. ROUND-1 / VIS-1: 联机镜像首领图 board_corners 逻辑列序 + recognize_board_map
# =============================================================================
def test_round1_vis1_mirrored_board_corners_and_scan_board_alignment():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)

    w, h = 1280, 720
    img = np.full((h, w, 3), (125, 130, 135), dtype=np.uint8)
    _draw_left_boss_bar(img)
    geo.update_viewport_from_image(img)
    assert geo.board_mirrored(w, h) is True

    corners = geo.board_corners(w, h, shop_expanded=True)
    # 逻辑 col=0 在屏幕右侧、col=7 在屏幕左侧，corners[0].x > corners[1].x
    assert corners[0].x > corners[1].x
    assert corners[3].x > corners[2].x

    mat = BoardSampling.matrix(corners, w, h)
    assert mat is not None
    inv = np.linalg.inv(mat)

    # 验证所有 7x4 逻辑格的拉正采样中心都精确落在 board_cell_point 附近（不反转为 6-col）
    for row in range(4):
        for col in range(7):
            win = BoardSampling.window(col, row)
            src_pt = np.float32([[[win.center.x, win.center.y]]])
            mapped = cv2.perspectiveTransform(src_pt, inv)[0][0]
            expected = geo.board_cell_point(col, row, w, h, shop_expanded=True)
            assert abs(float(mapped[0]) - expected.x) <= 12.0, f"col={col}, row={row} X 错位"
            assert abs(float(mapped[1]) - expected.y) <= 14.0, f"col={col}, row={row} Y 错位"

    # 在逻辑 (1, 2) 干员躯干位置绘制高纹理深色干员块，确认 scan_board 报告 (1, 2) 而非反转的 (5, 2)
    rng = np.random.default_rng(7)
    p_unit = geo.board_cell_point(1, 2, w, h, shop_expanded=True, is_drag_start=True)
    patch = img[p_unit.y - 20 : p_unit.y + 18, p_unit.x - 18 : p_unit.x + 18]
    patch[:] = rng.integers(0, 220, size=patch.shape, dtype=np.uint8)

    scan = vision.scan_board(img, [(1, 2), (5, 2), (3, 2)])
    assert (1, 2) in scan.scores
    assert (5, 2) not in scan.scores


@pytest.mark.parametrize("map_id", ["m01", "m04", "m11"])
def test_round1_vis1_recognize_board_map_mirrored(map_id: str):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)

    mirrored_img = _make_mirrored_board_image_from_ref(data_dir, map_id, shop_expanded=True)
    det_mid, det_sc, det_gap = vision.recognize_board_map(mirrored_img, shop_expanded=True)
    assert geo.board_mirrored(1280, 720) is True
    assert det_mid == map_id, f"镜像图应认出 {map_id}，实际={det_mid} (sc={det_sc}, gap={det_gap})"


# =============================================================================
# 2. ROUND-12 / VIS-7: 自定义 hand_area 仍保留首领 +0.5 偏移与 9 号位冻结遮罩
# =============================================================================
def test_round12_vis7_custom_hand_area_preserves_boss_shift_and_slot9_mask():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)
    w, h = 960, 540
    base_hand = geo.roi_hand_area(w, h)

    # 构造带右移接缝 + 9 号位右半边冻结按钮纹理的首领战帧
    img = np.full((h, w, 3), 165, dtype=np.uint8)
    slot_w = base_hand.w / 10.0
    start = base_hand.x + round(slot_w / 2)
    for i in range(11):
        x = start + round(i * slot_w)
        img[base_hand.y : base_hand.y + base_hand.h, x - 2 : x + 2] = 55
    # 冻结按钮覆盖 9 号位右半边
    s9_mid = start + round(9.5 * slot_w)
    img[base_hand.y + 4 : base_hand.y + base_hand.h - 4, s9_mid : min(w, s9_mid + 35)] = (180, 40, 15)
    img[base_hand.y + 4 : base_hand.y + base_hand.h - 4, s9_mid : min(w, s9_mid + 35) : 3] = (245, 230, 195)

    # 无偏移基准棋盘点
    geo.set_board_layout(0, 0)
    bp_unshifted = geo.board_cell_point(0, 0, w, h, shop_expanded=True)
    eq_unshifted = geo.equip_slot_point(0, w, h, shop_expanded=True)

    # 保存自定义 hand_area（偏移到接近移位后整备区）
    custom_hand_norm = [round(start / w, 4), round(base_hand.y / h, 4), round(base_hand.w / w, 4), round(base_hand.h / h, 4)]
    geo.set_roi_config({"aspect_mode": "auto", "rois": {"hand_area": custom_hand_norm}})
    manual_rect = geo.roi_hand_area(w, h)

    geo.update_viewport_from_image(img)
    assert geo.bench_shifted_right(w, h) is True
    assert geo.roi_hand_area(w, h) == manual_rect  # 仍尊重手动 hand_area
    # 棋盘和装备栏保留 +0.5 列偏移
    bp_shifted = geo.board_cell_point(0, 0, w, h, shop_expanded=True)
    eq_shifted = geo.equip_slot_point(0, w, h, shop_expanded=True)
    assert 20 <= (bp_shifted.x - bp_unshifted.x) <= 45
    assert 20 <= (eq_shifted.x - eq_unshifted.x) <= 45
    # 9 号位冻结遮罩仍生效，不误判 9 号位有人
    assert vision.detect_occupied_bench_slots(img) == []


# =============================================================================
# 3. ROUND-3: NativeMaaActions.press_key ADB 拒绝 + job.succeeded 校验
# =============================================================================
class _MockKeyJob:
    def __init__(self, succeeded):
        self.succeeded = succeeded

    def wait(self):
        return self


class _MockKeyCtrl:
    def __init__(self, *, info=None, down_ok=True, up_ok=True, click_key_ok=True, use_click_key=False):
        self.info = info or {}
        self.down_ok = down_ok
        self.up_ok = up_ok
        self.click_key_ok = click_key_ok
        self.use_click_key = use_click_key
        self.keys_down = []
        self.keys_up = []
        self.keys_clicked = []
        self.clicks = []
        self.swipes = []

    def post_click(self, x, y):
        self.clicks.append((x, y))
        return _MockKeyJob(True)

    def post_swipe(self, x0, y0, x1, y1, dur):
        self.swipes.append((x0, y0, x1, y1, dur))
        return _MockKeyJob(True)

    def __getattr__(self, name):
        if name == "post_key_down" and not self.use_click_key:
            def _down(vk):
                self.keys_down.append(vk)
                return _MockKeyJob(self.down_ok)
            return _down
        if name == "post_key_up" and not self.use_click_key:
            def _up(vk):
                self.keys_up.append(vk)
                return _MockKeyJob(self.up_ok)
            return _up
        if name == "post_click_key" and self.use_click_key:
            def _ck(vk):
                self.keys_clicked.append(vk)
                return _MockKeyJob(self.click_key_ok)
            return _ck
        raise AttributeError(name)


def test_round3_adb_skips_hotkeys_and_falls_back_to_touch():
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    fast = ActionTimings(0, 0, 0, 0, 0, 0, 0, 2)
    adb_ctrl = _MockKeyCtrl(info={"type": "adb", "input_methods": 1})
    actor = NativeMaaActions(adb_ctrl, geo, 1280, 720, prefer_hotkeys=True, timings=fast)

    assert actor.press_key(VK_D, "D") is False
    assert actor._hotkeys_supported is False
    assert not adb_ctrl.keys_down

    # 全新 ADB 实例直接执行 sell_bench_unit / refresh_shop / toggle_freeze / sell_board_unit
    adb_ctrl2 = _MockKeyCtrl(info={"type": "adb", "input_methods": 1})
    actor2 = NativeMaaActions(adb_ctrl2, geo, 1280, 720, prefer_hotkeys=True, timings=fast)
    actor2.sell_bench_unit(4, shop_expanded=True)
    actor2.sell_board_unit(2, 1, shop_expanded=True)
    actor2.refresh_shop(shop_expanded=True)
    actor2.toggle_freeze(shop_expanded=True)
    assert not adb_ctrl2.keys_down
    assert len(adb_ctrl2.swipes) == 2  # sell_bench + sell_board 直接拖拽，无多余前置点击
    assert len(adb_ctrl2.clicks) == 2  # refresh + freeze 点击按钮


@pytest.mark.parametrize("mode", ["down_fail", "up_fail", "click_key_fail"])
def test_round3_press_key_checks_job_succeeded_and_disables_hotkeys(mode: str):
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    fast = ActionTimings(0, 0, 0, 0, 0, 0, 0, 2)
    ctrl = _MockKeyCtrl(
        info={"type": "win32"},
        down_ok=(mode != "down_fail"),
        up_ok=(mode != "up_fail"),
        click_key_ok=(mode != "click_key_fail"),
        use_click_key=(mode == "click_key_fail"),
    )
    actor = NativeMaaActions(ctrl, geo, 1280, 720, prefer_hotkeys=True, timings=fast)
    actor.refresh_shop(shop_expanded=True)
    assert actor._hotkeys_supported is False
    # 失败后已立即回退到触控点击刷新按钮
    assert len(ctrl.clicks) == 1
    if mode == "down_fail":
        assert not ctrl.keys_up


# =============================================================================
# 4. V834-8 + ROUND-8: sell_bench_unit 收店态不误跑展开态 check_hand_full_fn
# =============================================================================
def test_v834_8_sell_bench_unit_runs_check_hand_full_only_after_reopen(monkeypatch):
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    fast = ActionTimings(0, 0, 0, 0, 0, 0, 0, 3)

    class _SimKbScreen:
        info = {"type": "win32"}
        succeeded = True

        def __init__(self):
            self.expanded = True
            self.clicks = []
            self.keys = []
            self.image = np.ones((720, 1280, 3), dtype=np.uint8)
            self.phase = SimpleNamespace(round_num=5, is_rest_phase=True, is_battle=False, is_ready=False, in_promo_pick=False)

        def wait(self):
            return self

        def get(self):
            return self.image

        def post_screencap(self):
            return self

        def post_click(self, x, y):
            self.clicks.append((x, y))
            toggle = geo.open_or_close_shop_btn(1280, 720, 1.0)
            if (x, y) == (toggle.x, toggle.y):
                self.expanded = not self.expanded
            return self

        def post_key_down(self, vk):
            self.keys.append((vk, self.expanded))
            return self

        def post_key_up(self, vk):
            return self

    scr = _SimKbScreen()
    vis = Mock()
    vis.same_frame_ocr.side_effect = lambda *a: patch.dict({}, {})
    vis.has_detail_panel.return_value = False
    vis.has_facing_prompt.return_value = False
    vis.is_rest_ui_ready_fast.side_effect = lambda *a, **kw: (True, scr.expanded)
    vis._has_free_pick_prices.return_value = False
    vis.read_equip_replace_cancel.return_value = None
    vis.read_state.side_effect = lambda *a, **kw: scr.phase
    vis.shop_toggle_expanded.side_effect = lambda *a, **kw: scr.expanded
    owner = SimpleNamespace(
        geo=geo,
        vision=vis,
        read_manual_control=lambda: {"paused": False, "pending_commands": []},
        _state_round_token=lambda s: s.round_num,
    )
    actor = NativeMaaActions(scr, geo, 1280, 720, prefer_hotkeys=True, timings=fast)
    actor.drag_view = OcrDragShop(owner, object(), scr.phase)

    observed_expanded_at_check: list[bool] = []
    # 首次仍满手牌触发 1 次重试，第二次不再满手牌
    responses = [True, False]

    def _check_full() -> bool:
        observed_expanded_at_check.append(scr.expanded)
        return responses.pop(0) if responses else False

    actor.sell_bench_unit(9, shop_expanded=True, check_hand_full_fn=_check_full)
    # 每次按键都在收店态完成，每次 check_hand_full_fn 都在恢复展开后执行！
    assert len(scr.keys) == 2
    assert all(exp is False for _, exp in scr.keys)
    assert observed_expanded_at_check == [True, True]
    assert scr.expanded is True

    # 收店镜头直接调用 sell_bench_unit(shop_expanded=False) 时跳过展开态 check_hand_full_fn
    actor.drag_view = None
    scr.expanded = False
    called_closed: list[bool] = []
    actor.sell_bench_unit(9, shop_expanded=False, check_hand_full_fn=lambda: (called_closed.append(True) or True))
    assert called_closed == []

    # drag_view 退出时因详情面板未关而未恢复展开商店 -> 也不得在收店态误跑 check_hand_full_fn
    scr.expanded = True
    def _after_key_open_detail(vk):
        vis.has_detail_panel.return_value = True
        return scr
    scr.post_key_down = _after_key_open_detail  # type: ignore[method-assign]
    actor.drag_view = OcrDragShop(owner, object(), scr.phase)
    called_unreopened: list[bool] = []
    actor.sell_bench_unit(9, shop_expanded=True, check_hand_full_fn=lambda: (called_unreopened.append(True) or True))
    assert scr.expanded is False
    assert called_unreopened == []


# =============================================================================
# 5. VIS-2: _read_banner_round 不将 1O/1l/1I/1S 截成第 1 回合
# =============================================================================
@pytest.mark.parametrize("raw,expected", [
    ("回合 1O", (10, False)),
    ("回合 1l", (11, False)),
    ("回合 1I", (11, False)),
    ("回合 1S", (15, False)),
    ("回合 1O 休息一下", (10, False)),
    ("回合 1X", (None, False)),
    ("回合 1st", (None, False)),
    ("回合 IS", (None, False)),
    ("回合 1", (1, False)),
    ("回合 14 休整", (14, False)),
])
def test_vis2_banner_round_never_truncates_letter_suffix_to_round_1(raw: str, expected: tuple[int | None, bool]):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    got = vision._read_banner_round(None, blank, [OcrBox(raw, 440, 20, 120, 24, 0.95)])
    assert got == expected
    if raw not in ("回合 1",):
        assert got[0] != 1


def test_vis2_banner_round_prefers_zoomed_badge_reread_on_1O():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    badge_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    badge_img[22:42, 480:516] = (170, 170, 170)
    badge_img[26:38, 490:496] = (20, 20, 20)
    calls = []

    def _zoom_ocr(_img, _rect):
        calls.append(_img.shape[:2])
        return [OcrBox("15", 8, 8, 40, 24, 0.99)]

    vision = StrongholdVision(geo, data_dir, ocr_fn=_zoom_ocr)
    # 若 1O 被直接截成 1 或跳过放大重读，就不会走 _zoom_ocr 返回 15
    res = vision._read_banner_round(object(), badge_img, [OcrBox("回合 1O", 443, 20, 70, 23, 0.95)])
    assert len(calls) == 1
    assert res == (15, False)


# =============================================================================
# 6. VIS-3: read_state 覆盖左侧弹窗标题区 + 补齐拦截关键词
# =============================================================================
@pytest.mark.parametrize("boxes", [
    [OcrBox("道具补给", 176, 29, 184, 48, 0.99), OcrBox("准备就绪", 1150, 90, 90, 28, 0.99)],
    [OcrBox("战术决策", 176, 29, 184, 48, 0.99), OcrBox("准备就绪", 1150, 90, 90, 28, 0.99)],
    [OcrBox("无需消耗资金，获取道具奖励。", 430, 30, 320, 28, 0.98), OcrBox("准备就绪", 1150, 90, 90, 28, 0.99)],
    [OcrBox("进行协同调整，做好迎战准备", 430, 30, 320, 28, 0.98), OcrBox("准备就绪", 1150, 90, 90, 28, 0.99)],
])
def test_vis3_read_state_intercepts_left_title_and_popup_subtitles(boxes: list[OcrBox]):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    top = geo.roi_top_banner(1280, 720)
    assert top.x <= int(1280 * 0.12) + 1 and top.x + top.w >= int(1280 * 0.65)
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    vision = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(boxes))
    st = vision.read_state(object(), img)
    assert st.is_rest_phase is False
    assert st.is_ready is False


# =============================================================================
# 7. VIS-4: 4:3 (1600x1200) 与 21:9 (2560x1080) 全链路视口锚定验证
# =============================================================================
@pytest.mark.parametrize("size,exp_vp", [
    ((1600, 1200), (0, 150, 1600, 900)),
    ((2560, 1080), (320, 0, 1920, 1080)),
])
def test_vis4_viewport_anchoring_4_3_and_21_9(size: tuple[int, int], exp_vp: tuple[int, int, int, int]):
    w, h = size
    vx, vy, vw, vh = exp_vp
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    assert geo.resolve_viewport(w, h) == exp_vp
    s = geo.base_scale(vw, vh)

    # 1) detect_shop_theme 在有效视口顶栏绘制可露希尔蓝色特征，黑边全黑
    img_theme = np.zeros((h, w, 3), dtype=np.uint8)
    img_theme[vy + 10 : vy + 50, vx + int(vw * 0.45) : vx + int(vw * 0.55)] = (210, 110, 40)
    vision = StrongholdVision(geo, data_dir)
    assert vision.detect_shop_theme(img_theme) == "closure"

    # 2) read_active_strategy_portrait 采样圆心落在视口内并与 active_strategy_btn 对齐
    sampled_centers: list[tuple[float, float]] = []
    vision._load_strategy_portrait_bank = lambda: {"band_amiya": object()}  # type: ignore[method-assign]
    def _spy_match(_img, cx, cy, rad, _bank):
        sampled_centers.append((cx, cy))
        return ("band_amiya", 0.92, 0.25)
    vision._match_strategy_portrait_circle = _spy_match  # type: ignore[method-assign]
    sid, sc, _ = vision.read_active_strategy_portrait(img_theme, ui_scale=1.0)
    assert sid == "band_amiya" and sc >= 0.90
    btn = geo.active_strategy_btn(w, h, k=1.0)
    assert abs(sampled_centers[0][0] - btn.x) <= 2.0
    assert abs(sampled_centers[0][1] - btn.y) <= 2.0

    # 3) read_strategy_pick_screen 联机 top_roi 落在视口内
    strat_boxes = [
        OcrBox("2/3 选择策略 请选择策略", vx + int(vw * 0.35), vy + int(vh * 0.04), 220, 26, 0.99),
        OcrBox("阿米娅", vx + int(vw * 0.30), vy + int(vh * 0.45), 90, 26, 0.98),
        OcrBox("确认选择", vx + int(vw * 0.78), vy + int(vh * 0.85), 100, 28, 0.99),
    ]
    vision_sp = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(strat_boxes))
    vision_sp.scan_strategy_grid_portraits = lambda *a, **kw: []  # type: ignore[method-assign]
    ok_sp, cands_sp, c_pt = vision_sp.read_strategy_pick_screen(object(), img_theme, coop_mode=True)
    assert ok_sp is True and len(cands_sp) == 1 and c_pt is not None

    # 4) read_reward_decision_screen（单人 + 联机）与 _check_coop_top_right_turn_teal
    img_coop = np.zeros((h, w, 3), dtype=np.uint8)
    img_coop[vy : vy + vh, vx : vx + vw] = 28
    # 视口右上角青绿轮次条
    img_coop[vy + int(vh * 0.04) : vy + int(vh * 0.10), vx + int(vw * 0.72) : vx + int(vw * 0.85)] = (170, 210, 40)
    has_px, teal = _check_coop_top_right_turn_teal(img_coop, viewport=exp_vp)
    assert has_px is True and teal >= 0.15
    # 不传 viewport 时也能自动识别非 16:9 视口
    has_px_auto, teal_auto = _check_coop_top_right_turn_teal(img_coop)
    assert has_px_auto is True and teal_auto >= 0.15

    rew_boxes = [
        OcrBox("道具补给", vx + int(vw * 0.14), vy + int(vh * 0.05), 140, 32, 0.99),
        OcrBox("维式重锤", vx + int(vw * 0.25), vy + int(vh * 0.40), 110, 26, 0.98),
        OcrBox("盟约之币", vx + int(vw * 0.50), vy + int(vh * 0.40), 110, 26, 0.98),
        OcrBox("确认选择", vx + int(vw * 0.50), vy + int(vh * 0.65), 100, 28, 0.99),
    ]
    vision_rw = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(rew_boxes))
    rd = vision_rw.read_reward_decision_screen(object(), img_coop, coop_mode=False)
    assert rd is not None and rd.kind == "tactical_reward" and rd.confirm_point is not None

    # 5) _read_detail_equips 在视口左侧画白框，21:9/4:3 均可命中
    img_eq = np.zeros((h, w, 3), dtype=np.uint8)
    y_eq = vy + int(round(620.0 * s))
    h_eq = int(round(70.0 * s))
    x_l = vx + int(round(40.0 * s))
    x_r = vx + int(round(130.0 * s))
    img_eq[y_eq : y_eq + h_eq, x_l - 2 : x_l + 2] = 240
    img_eq[y_eq : y_eq + h_eq, x_r - 2 : x_r + 2] = 240
    eq_ocr_box = OcrBox("维式重锤", vx + int(round(160.0 * s)), y_eq, 120, 24, 0.99)
    vision_eq = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr([eq_ocr_box]))
    assert vision_eq._read_detail_equips(object(), img_eq, operator_name="阿米娅") == ["维式重锤"]

    # 6) read_detail_panel._is_title_box 在 21:9 (cx=vx+220 > 380) 与 4:3 (cy=vy+300 > 360) 均正确识别标题框
    img_det = np.zeros((h, w, 3), dtype=np.uint8)
    hp_y = vy + int(round(510.0 * s))
    img_det[hp_y : hp_y + 8, vx + int(round(20.0 * s)) : vx + int(round(520.0 * s))] = (210, 130, 30)
    det_boxes = [
        OcrBox("阿米娅", vx + int(round(180.0 * s)), vy + int(round(285.0 * s)), 90, 28, 0.99),
        OcrBox("特质", vx + int(round(80.0 * s)), vy + int(round(390.0 * s)), 60, 22, 0.99),
        OcrBox("维式重锤", vx + int(round(180.0 * s)), vy + int(round(430.0 * s)), 110, 24, 0.99),
    ]
    vision_det = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(det_boxes))
    dr = vision_det.read_detail_panel(object(), img_det)
    assert dr.name == "阿米娅" and dr.kind == "operator"

    # 7) _read_shop_bars + read_state 端到端在 4:3 (vy=150) 下读取可露希尔等级竖条与卡片价格
    if size == (1600, 1200):
        img_cl = np.zeros((h, w, 3), dtype=np.uint8)
        img_cl[vy : vy + vh, vx : vx + vw] = (245, 119, 236)
        s_ui = geo.base_scale(vw, vh)
        ux = vx + int(round(vw * 0.175))
        s2 = 2 * s_ui
        bar_y1 = round((vy + vh) - 110 * s2)
        bar_y2 = round((vy + vh) - 95 * s2)
        bar_w = max(2, round(5 * s2))
        gap = round(7 * s2)
        for dx in (-gap // 2, gap // 2):
            bx0 = round(ux + dx - bar_w / 2)
            img_cl[bar_y1 + 2 : bar_y2 - 2, bx0 : bx0 + bar_w] = (20, 15, 20)
        assert vision._read_shop_bars(img_cl, ux, s_ui, bottom=vy + vh) == 2

        card4 = geo.shop_card_rect(4, w, h, 1.0, theme="closure")
        st_boxes = [
            OcrBox("回合 3 休息一下", vx + int(vw * 0.42), vy + int(vh * 0.04), 180, 26, 0.99),
            OcrBox("准备就绪", vx + int(vw * 0.88), vy + int(vh * 0.12), 100, 28, 0.99),
            OcrBox("收起", vx + int(vw * 0.88), vy + int(vh * 0.92), 60, 24, 0.99),
            OcrBox("LEVEL", ux - 24, vy + int(vh * 0.78), 48, 20, 0.99),
            OcrBox("升级", ux - 24, vy + int(vh * 0.92), 48, 22, 0.99),
            OcrBox("3", card4.center.x + int(vw * 0.03), vy + int(vh * 0.76), 24, 24, 0.98),
            OcrBox("阿米娅", card4.center.x - 30, vy + int(vh * 0.91), 70, 26, 0.99),
        ]
        vis_cl = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(st_boxes))
        st_cl = vis_cl.read_state(object(), img_cl, theme="closure")
        assert st_cl.is_rest_phase is True
        assert st_cl.level == 2
        assert 4 in st_cl.shop_cards and st_cl.shop_cards[4].name == "阿米娅" and st_cl.shop_cards[4].price == 3


# =============================================================================
# 8. VIS-5: 全部 11 名拉丁文干员大小写折叠 + 去点匹配
# =============================================================================
LATIN_OPERATORS = [
    "Mon3tr",
    "Miss.Christine",
    "W",
    "Raidian",
    "Mechanist",
    "Misery",
    "Pith",
    "Sharp",
    "Stormeye",
    "Touch",
    "领主·Sharp",
]


@pytest.mark.parametrize("canonical", LATIN_OPERATORS)
def test_vis5_latin_operators_case_and_dot_insensitive(canonical: str):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    matcher = CardNameMatcher(data_dir)
    vision = StrongholdVision(geo, data_dir)

    variants = {
        canonical,
        canonical.upper(),
        canonical.lower(),
        canonical.replace(".", ""),
        canonical.replace(".", " "),
        canonical.replace(".", "").upper(),
        canonical.replace(".", "").lower(),
        canonical.replace("·", " "),
        canonical.replace("·", "").upper(),
    }
    for v in variants:
        hit = matcher.match_with_confidence(v, in_shop_only=False)
        assert hit is not None, f"未能匹配变体 {v!r} -> {canonical!r}"
        name, kind, conf = hit
        assert name == canonical
        assert kind == "operator"
        assert conf >= 0.85

        # _classic_card_name 精确查表路径同样支持
        card = geo.shop_card_rect(4, 1280, 720, 1.0)
        vision._custom_ocr_fn = lambda _img, _rect, txt=v: [OcrBox(txt, 10, 10, 80, 20, 0.96)]
        c_hit = vision._classic_card_name(object(), np.zeros((720, 1280, 3), np.uint8), card, matcher.clean_to_entry, set())
        assert c_hit is not None and c_hit[0] == canonical and c_hit[2] >= 0.85

    # 出池干员大写时仍被商店池拦截
    assert matcher.match_with_confidence("PITH（优等生）", in_shop_only=True) is None


# =============================================================================
# 9. VIS-6: read_packet_slim_controls 经典 90% 刷新费放大 OCR + 视口锚定 up_roi
# =============================================================================
def test_vis6_read_packet_slim_controls_classic_90_and_widescreen():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)

    # 1) 经典 90% UI 面板（1280x720）：panel_scale 返回 0.9，复用 refresh_cost_rect 读出真实刷新费 2
    img = np.full((720, 1280, 3), 33, dtype=np.uint8)
    # 按 classic_shop.panel_scale(0.9) 的青色细框：300x300 缩略图中 columns[51:61] 与 [285:297] 及行 [264:295]
    side = round(300 * geo.base_scale(1280, 720))  # 200px
    corner = np.full((300, 300, 3), 33, dtype=np.uint8)
    corner[83:235, 55:58] = (153, 174, 31)
    corner[83:235, 290:293] = (153, 174, 31)
    corner[280:284, 90:247] = (153, 174, 31)
    img[720 - side : 720, 1280 - side : 1280] = cv2.resize(corner, (side, side), interpolation=cv2.INTER_NEAREST)
    assert classic_shop.panel_scale(img, geo) == 0.9

    controls_90 = geo.roi_right_controls(1280, 720, 0.9)
    cost_rect = classic_shop.refresh_cost_rect(controls_90)
    seen_rects: list[PixelRect] = []

    def _ocr_classic(_im, rect: PixelRect):
        seen_rects.append(rect)
        if rect == controls_90:
            return [OcrBox("刷新", controls_90.x + 210, controls_90.y + 80, 50, 24, 0.98)]
        if rect == cost_rect:
            return [OcrBox("2", rect.x + 2, rect.y + 2, 12, 16, 0.96)]
        return []

    vision = StrongholdVision(geo, data_dir, ocr_fn=_ocr_classic)
    res = vision.read_packet_slim_controls(object(), img, k=1.0)
    assert res.refresh_cost == 2
    assert cost_rect in seen_rects

    # 2) 21:9 (2560x1080) 与 4:3 (1600x1200) 的 up_roi 锚定视口且宽 >= 0.50vw，命中 1 级升级卡
    for (w, h), (vx, vy, vw, vh), anchor_pt in (
        ((2560, 1080), (320, 0, 1920, 1080), (1032, 920)),
        ((1600, 1200), (0, 150, 1600, 900), (520, 820)),
    ):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        recorded: list[PixelRect] = []

        def _ocr_vp(_im, rect: PixelRect, pt=anchor_pt):
            recorded.append(rect)
            if rect.x <= pt[0] < rect.x + rect.w and rect.y <= pt[1] < rect.y + rect.h:
                return [OcrBox("LEVEL", pt[0] - 20, pt[1] - 10, 40, 20, 0.99), OcrBox("确认升级", pt[0] - 20, pt[1] + 20, 60, 20, 0.99)]
            return []

        vis_vp = StrongholdVision(geo, data_dir, ocr_fn=_ocr_vp)
        out = vis_vp.read_packet_slim_controls(object(), frame, k=0.9)
        assert out.upgrade_pending is True
        assert out.upgrade_button_center is not None and out.upgrade_button_center[0] == anchor_pt[0]
        up_rect = recorded[-1]
        assert up_rect.x == vx and up_rect.y == vy + int(vh * 0.70)
        assert up_rect.w >= int(vw * 0.50)


# =============================================================================
# 10. VIS-8: normalize_and_validate_roi_config 保留 custom 全屏视口
# =============================================================================
def test_vis8_custom_full_viewport_preserved_while_auto_and_16_9_folded():
    norm_custom, err = normalize_and_validate_roi_config({"aspect_mode": "custom", "viewport": [0.0, 0.0, 1.0, 1.0]})
    assert err is None and norm_custom is not None
    assert norm_custom["viewport"] == [0.0, 0.0, 1.0, 1.0]

    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    geo.set_roi_config(norm_custom)
    assert geo.resolve_viewport(2400, 1080) == (0, 0, 2400, 1080)
    assert geo.resolve_viewport(1920, 1200) == (0, 0, 1920, 1200)

    for mode in ("auto", "16:9"):
        norm_m, err_m = normalize_and_validate_roi_config({"aspect_mode": mode, "viewport": [0.0, 0.0, 1.0, 1.0]})
        assert err_m is None and norm_m is not None
        assert norm_m["viewport"] is None


# =============================================================================
# 11. VIS-9: read_state 修正 ursus/兜底 terminal 商店最低等级下界 4/2/1
# =============================================================================
@pytest.mark.parametrize("theme", ["ursus", "terminal"])
@pytest.mark.parametrize("ux_ratio,expected_min_lv", [(0.10, 4), (0.18, 2), (0.30, 1)])
def test_vis9_read_state_min_level_bounds_4_2_1(theme: str, ux_ratio: float, expected_min_lv: int):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    ux = int(round(1280 * ux_ratio))

    top_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)
    collapse_roi = geo.roi_collapse_label(1280, 720)
    strip_roi = geo.roi_shop_strip(1280, 720)

    def _ocr(_img, rect):
        if rect == top_roi:
            return [OcrBox("回合 4 休息一下", 520, 20, 180, 24, 0.99)]
        if rect == ready_roi:
            return [OcrBox("准备就绪", 1150, 90, 90, 26, 0.99)]
        if rect == collapse_roi:
            return [OcrBox("收起", 1140, 660, 50, 22, 0.99)]
        if rect == strip_roi:
            return [OcrBox("LEVEL", ux - 20, 560, 40, 20, 0.99), OcrBox("升级", ux - 20, 650, 40, 20, 0.99)]
        return []

    vision = StrongholdVision(geo, data_dir, ocr_fn=_ocr)
    st = vision.read_state(object(), frame, theme=theme, controls_only=True)
    assert st.level == expected_min_lv


# =============================================================================
# 12. V834-4: locate_decision_card_by_meta 拦截已被选择/置灰卡 + 金币冲突 contradictory
# =============================================================================
def test_v834_4_locate_decision_card_filters_taken_grayed_and_coin_conflict():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)

    # 1) 同名悬赏卡：左卡含「已被选择」，右卡正常 -> 必须跳过左卡、选中右卡
    blank = np.full((720, 1280, 3), 24, dtype=np.uint8)
    boxes_same_name = [
        OcrBox("已被选择", 210, 150, 90, 22, 0.99),
        OcrBox("悬赏·特异III", 190, 190, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", 140, 240, 250, 24, 0.97),
        OcrBox("悬赏·特异III", 580, 190, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", 520, 240, 250, 24, 0.97),
    ]
    target_same = [{
        "opt_idx": 3, "kind": "bounty", "name": "悬赏·特异III",
        "desc": "为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", "coin": 2,
    }]
    with patch.object(vision, "_run_ocr", return_value=boxes_same_name):
        loc = vision.locate_decision_card_by_meta(None, blank, target_same, coop_mode=True)
    assert loc["matched"] is not None
    assert loc["matched"]["tap_point"][0] >= 500  # 命中右侧可用卡，非左侧已选卡

    # 2) 仅剩已选卡（含模糊装备名「维式重锤」vs「灼燃维式重锤」）-> 必须返回 matched=None
    boxes_taken_only = [
        OcrBox("已被选", 210, 150, 70, 22, 0.99),
        OcrBox("维式重锤", 190, 190, 120, 26, 0.99),
        OcrBox("攻击力+15%", 170, 240, 160, 24, 0.97),
    ]
    with patch.object(vision, "_run_ocr", return_value=boxes_taken_only):
        loc_none = vision.locate_decision_card_by_meta(
            None, blank, [{"opt_idx": 1, "kind": "equip", "name": "灼燃维式重锤", "desc": "攻击力+25%", "coin": 0}],
            coop_mode=True,
        )
    assert loc_none["matched"] is None

    # 3) 视觉置灰卡（暗灰禁用 + 浅灰蒙层）均被过滤，仅选中高亮活跃卡
    vis_img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    # 左卡：浅灰蒙层（实机队友已选风格）
    cv2.rectangle(vis_img, (120, 150), (390, 320), (150, 150, 150), -1)
    # 中卡：暗灰置灰卡
    cv2.rectangle(vis_img, (465, 150), (735, 320), (34, 34, 34), -1)
    cv2.rectangle(vis_img, (483, 175), (710, 200), (80, 80, 80), -1)
    # 右卡：高亮活跃卡
    cv2.rectangle(vis_img, (810, 150), (1080, 320), (28, 28, 30), -1)
    cv2.rectangle(vis_img, (810, 150), (1080, 320), (235, 235, 235), 2)
    cv2.rectangle(vis_img, (828, 175), (1055, 200), (242, 242, 242), -1)
    cv2.rectangle(vis_img, (828, 225), (960, 245), (220, 195, 45), -1)
    boxes_vis = [
        OcrBox("悬赏·特异III", 190, 175, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", 140, 230, 230, 24, 0.97),
        OcrBox("悬赏·特异III", 535, 175, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", 485, 230, 230, 24, 0.97),
        OcrBox("悬赏·特异III", 880, 175, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只雪孩子，将其击倒者获得2资金", 830, 230, 230, 24, 0.97),
    ]
    with patch.object(vision, "_run_ocr", return_value=boxes_vis):
        loc_vis = vision.locate_decision_card_by_meta(None, vis_img, target_same, coop_mode=True)
    assert loc_vis["matched"] is not None
    assert loc_vis["matched"]["tap_point"][0] >= 810

    # 4) 金币数冲突记为 contradictory=True，拒选错金币近似敌怪悬赏卡
    boxes_coin_conflict = [
        OcrBox("悬赏·特异II", 580, 190, 130, 26, 0.99),
        OcrBox("为自身接下来两场作战添加1只萨卡兹枯朽战士，将其击倒者获得1资金", 500, 240, 280, 24, 0.97),
    ]
    target_coin2 = [{
        "opt_idx": 4, "kind": "bounty", "name": "悬赏·特异II",
        "desc": "为自身接下来两场作战添加1只萨卡兹枯朽战士组长，将其击倒者获得2资金", "coin": 2,
    }]
    with patch.object(vision, "_run_ocr", return_value=boxes_coin_conflict):
        loc_cc = vision.locate_decision_card_by_meta(None, blank, target_coin2, coop_mode=True)
    assert loc_cc["matched"] is None

    # 5) 密集 1x6 布局中，邻卡的「已被选择」绝不误伤本卡
    boxes_dense_1x6 = [
        OcrBox("维式重锤", 180, 260, 100, 24, 0.99),
        OcrBox("攻击力+15%", 170, 310, 120, 20, 0.97),
        OcrBox("已被选择", 380, 225, 80, 22, 0.99),
        OcrBox("盟约之币", 370, 260, 100, 24, 0.99),
        OcrBox("装备时销毁", 365, 310, 110, 20, 0.97),
    ]
    with patch.object(vision, "_run_ocr", return_value=boxes_dense_1x6):
        loc_d = vision.locate_decision_card_by_meta(
            None, blank,
            [
                {"opt_idx": 1, "kind": "equip", "name": "盟约之币", "desc": "装备时销毁", "coin": 0},
                {"opt_idx": 0, "kind": "equip", "name": "维式重锤", "desc": "攻击力+15%", "coin": 0},
            ],
            coop_mode=True,
        )
    assert loc_d["matched"] is not None
    assert loc_d["matched"]["opt_idx"] == 0 and loc_d["matched"]["name"] == "维式重锤"


# =============================================================================
# 13. FLOW-5: 联机 6 选一跨帧空间坐标 + 文本标签匹配与排除（不依赖易变 col_idx）
# =============================================================================
def test_flow5_spatial_option_matching_survives_col_idx_shift():
    # Frame 1: 3 张卡（#0 置灰卡、#1 目标卡A、#2 邻卡B）
    opt_a_f1 = RewardOptionReading(
        col_idx=1, label="维式重锤", tap_point=(600, 260), score=58.0,
        raw_text="维式重锤 攻击力+15%", available=True, layout="coop_2x3",
        bbox=(470, 180, 730, 330),
    )
    opt_b_f1 = RewardOptionReading(
        col_idx=2, label="盟约之币", tap_point=(940, 260), score=130.0,
        raw_text="盟约之币 装备时销毁", available=True, layout="coop_2x3",
        bbox=(810, 180, 1070, 330),
    )

    # Frame 2: #0 置灰卡漏识，导致原 #1 变成 col_idx=0，原 #2 变成 col_idx=1
    opt_a_f2 = RewardOptionReading(
        col_idx=0, label="维式重锤", tap_point=(604, 262), score=58.0,
        raw_text="维式重锤 攻击力+15%", available=True, layout="coop_2x3",
        bbox=(474, 182, 734, 332),
    )
    opt_b_f2 = RewardOptionReading(
        col_idx=1, label="盟约之币", tap_point=(938, 258), score=130.0,
        raw_text="盟约之币 装备时销毁", available=True, layout="coop_2x3",
        bbox=(808, 178, 1068, 328),
    )

    # 跨帧匹配必须按空间坐标 + 文本找到原卡 opt_a_f2 (col_idx=0)，而非错匹配新 col_idx=1 的 opt_b_f2！
    matched = match_coop_reward_option(opt_a_f1, [opt_a_f2, opt_b_f2], frame_size=(1280, 720))
    assert matched is opt_a_f2

    # 排除 opt_a_f1 后，在 Frame 2 中 opt_a_f2 仍被排除，而挪到 col_idx=1 的 opt_b_f2 不受误排！
    assert is_coop_option_excluded(opt_a_f2, [opt_a_f1], frame_size=(1280, 720)) is True
    assert is_coop_option_excluded(opt_b_f2, [opt_a_f1], frame_size=(1280, 720)) is False

    # 空间键在 col_idx 偏移后仍保持一致
    assert coop_option_spatial_key(opt_a_f1, frame_size=(1280, 720)) == coop_option_spatial_key(opt_a_f2, frame_size=(1280, 720))
    assert coop_option_spatial_key(opt_a_f1, frame_size=(1280, 720)) != coop_option_spatial_key(opt_b_f2, frame_size=(1280, 720))


# =============================================================================
# 14. Coop-Hotfix01 融合专项回归（镜像整备/装备左到右、无红血条蓝门镜头、上下排确认键、短名双行定位）
# =============================================================================
def _draw_right_cyan_goal(img: np.ndarray, *, view: str, vx: int = 0, vy: int = 0, vw: int | None = None, vh: int | None = None) -> None:
    """在合成帧上绘制 detect_right_goal 可识别的右侧青色蓝门上下沿横杠（不含左侧红血条）。"""
    h, w = img.shape[:2]
    vw = w if vw is None else vw
    vh = h if vh is None else vh
    params = {
        "battle": (0.695, 0.537, 0.668, 0.080),
        "collapsed": (0.645, 0.506, 0.622, 0.070),
        "expanded": (0.590, 0.403, 0.492, 0.058),
    }
    cx, top, bottom, span = params[view]
    mid = vx + round(cx * vw)
    half = round(span * vw * 0.48)
    y_top = vy + round(top * vh)
    y_bot = vy + round(bottom * vh)
    # HSV≈(98, 220, 240) -> BGR=(240, 200, 30)
    img[y_top - 1 : y_top + 2, mid - half : mid + half] = (240, 200, 30)
    img[y_bot - 1 : y_bot + 2, mid - half : mid + half] = (240, 200, 30)


def test_hotfix01_mirrored_bench_stays_unmirrored_and_equips_stay_left_to_right():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    w, h = 1280, 720

    # 普通镜头下的基准整备与装备坐标
    bench_normal = [geo.bench_slot_point(i, w, h, shop_expanded=True) for i in range(10)]
    equip_exp_normal = [geo.equip_slot_point(i, w, h, shop_expanded=True) for i in range(5)]
    equip_col_normal = [geo.equip_slot_point(i, w, h, shop_expanded=False) for i in range(5)]

    # 切入联机右侧镜像首领图
    img = np.full((h, w, 3), 50, dtype=np.uint8)
    _draw_left_boss_bar(img)
    geo.update_viewport_from_image(img, k=1.0)
    assert geo.board_mirrored(w, h) is True
    assert geo.bench_shifted_right(w, h) is False

    # 1) 整备区保持原位完全不变（既不镜像也不右移）
    bench_mir = [geo.bench_slot_point(i, w, h, shop_expanded=True) for i in range(10)]
    assert bench_mir == bench_normal
    assert all(bench_mir[i].x < bench_mir[i + 1].x for i in range(9))

    # 2) 装备区整体左移但 0..4 严格保持从左到右编号（对齐 Hotfix01 720p 实机：展开 292..607，收起 255..642）
    equip_exp_mir = [geo.equip_slot_point(i, w, h, shop_expanded=True) for i in range(5)]
    equip_col_mir = [geo.equip_slot_point(i, w, h, shop_expanded=False) for i in range(5)]
    assert all(equip_exp_mir[i].x < equip_exp_mir[i + 1].x for i in range(4))
    assert all(equip_col_mir[i].x < equip_col_mir[i + 1].x for i in range(4))
    assert abs(equip_exp_mir[0].x - 292) <= 10 and abs(equip_exp_mir[4].x - 607) <= 10
    assert abs(equip_col_mir[0].x - 255) <= 10 and abs(equip_col_mir[4].x - 642) <= 10
    # 整体相对正常镜头明显左移
    assert equip_exp_mir[0].x < equip_exp_normal[0].x - 100
    assert equip_col_mir[0].x < equip_col_normal[0].x - 100
    # roi_equip_row 完整包住左移后的 0..4 号装备槽
    eq_row = geo.roi_equip_row(w, h, shop_expanded=True)
    assert eq_row.x <= equip_exp_mir[0].x < equip_exp_mir[4].x <= eq_row.x + eq_row.w

    # 3) 棋盘依然水平镜像且 board_corners 仍保持 ROUND-1/VIS-1 逻辑列序
    assert geo.board_cell_point(5, 1, w, h, shop_expanded=True).x < geo.board_cell_point(0, 1, w, h, shop_expanded=True).x
    corners = geo.board_corners(w, h, shop_expanded=True)
    assert corners[0].x > corners[1].x


@pytest.mark.parametrize("shop_expanded,view", [(True, "expanded"), (False, "collapsed")])
def test_hotfix01_confirm_boss_rest_camera_detects_right_goal_without_boss_bar(shop_expanded: bool, view: str):
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    w, h = 1280, 720
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    _draw_right_cyan_goal(img, view=view)

    # 无左侧红血条时 update_viewport_from_image 不会擅自镜像，但 detect_right_goal 可检出
    geo.update_viewport_from_image(img)
    assert geo.board_mirrored(w, h) is False
    assert geo.overlay_right_goal(w, h) == view

    # 镜头态不匹配时拒绝镜像
    assert geo.confirm_boss_rest_camera(img, shop_expanded=not shop_expanded) is False
    assert geo.board_mirrored(w, h) is False

    # 镜头态匹配时确认右侧镜像棋盘
    assert geo.confirm_boss_rest_camera(img, shop_expanded=shop_expanded) is True
    assert geo.board_mirrored(w, h) is True
    assert geo.overlay_right_goal(w, h) == view


def test_hotfix01_drag_shop_confirms_boss_rest_camera_only_for_coop_r14_r15():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    _draw_right_cyan_goal(img, view="expanded")

    vis = Mock()
    vis.geo = geo
    vis.has_detail_panel.return_value = False
    vis.is_rest_ui_ready_fast.return_value = (True, True)
    vis._has_free_pick_prices.return_value = False

    job = SimpleNamespace(succeeded=True, get=lambda: img, wait=lambda: job)
    ctrl = SimpleNamespace(post_screencap=lambda: job)
    actor = SimpleNamespace(w=1280, h=720, k=1.0, ctrl=ctrl, _check_input=lambda: None)

    # 单人 R14 与联机 R10 均不触发 confirm_boss_rest_camera
    for play_mode, rnd in (("solo", 14), ("coop", 10)):
        geo.set_board_layout(0, 0)
        owner = SimpleNamespace(
            vision=vis,
            _play_mode=play_mode,
            read_manual_control=lambda: {"pending_commands": []},
            _state_round_token=lambda s: s.round_num,
        )
        shop = OcrDragShop(owner, object(), SimpleNamespace(round_num=rnd, in_promo_pick=False))
        assert shop._sample(actor, before=True, verify=False) is True
        assert geo.board_mirrored(1280, 720) is False

    # 联机 R14 / R15 / "?" 触发 confirm_boss_rest_camera 并切为镜像棋盘
    for rnd in (14, 15, "?"):
        geo.set_board_layout(0, 0)
        owner = SimpleNamespace(
            vision=vis,
            _play_mode="coop",
            read_manual_control=lambda: {"pending_commands": []},
            _state_round_token=lambda s: s.round_num,
        )
        shop = OcrDragShop(owner, object(), SimpleNamespace(round_num=rnd, in_promo_pick=False))
        assert shop._sample(actor, before=True, verify=False) is True
        assert geo.board_mirrored(1280, 720) is True


def test_hotfix01_coop_inline_confirm_tiny_latin_noise_and_short_enemy_two_lines():
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vision = StrongholdVision(geo, data_dir)

    # 1) is_coop_inline_confirm 覆盖上下排选中卡的「☑确认选择」及 4:3 视口偏移
    assert is_coop_inline_confirm("☑确认选择", 310, 720) is True
    assert is_coop_inline_confirm("☐ 确认选择", 634, 720) is True
    assert is_coop_inline_confirm("确认选择", 150 + 0.42 * 900, 900, top=150) is True
    assert is_coop_inline_confirm("确认选择", 150, 720) is False
    assert is_coop_inline_confirm("确认", 310, 720) is False

    # 2) cluster_coop_reward_options：上排确认键不裁掉下排 3 张卡，且过滤边栏 C/V 和底部 MVC/TC 噪点
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    coords = [
        (184, 137, 454, 285), (526, 137, 796, 285), (868, 137, 1138, 285),
        (184, 410, 454, 560), (526, 410, 796, 560), (868, 410, 1138, 560),
    ]
    boxes: list[OcrBox] = [
        # 上排第 1 张卡抬起后底部出现的内联确认键（cy=312 < 0.62*720），绝不可裁掉第二排卡片！
        OcrBox("☑确认选择", 260, 298, 110, 28, 0.99),
        # 左侧边栏微小拉丁图标 C/V 与底部微小 MVC/TC 噪点
        OcrBox("C", 118, 220, 18, 22, 0.95),
        OcrBox("MVC", 300, 590, 26, 20, 0.95),
    ]
    for i, (x0, y0, x1, y1) in enumerate(coords):
        cv2.rectangle(img, (x0, y0), (x1, y1), (28, 28, 30), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (235, 235, 235), 2)
        cv2.rectangle(img, (x0 + 18, y0 + 18), (x1 - 18, y0 + 38), (242, 242, 242), -1)
        cv2.rectangle(img, (x0 + 18, y0 + 62), (x0 + 120, y0 + 78), (220, 195, 45), -1)
        boxes.append(OcrBox(f"悬赏·特异I", x0 + 70, y0 + 16, 120, 24, 0.98))
        boxes.append(OcrBox(f"为自身接下来两场作战添加1只妖怪{i}获得1资金", x0 + 16, y0 + 75, 230, 24, 0.97))

    res = cluster_coop_reward_options(
        img, boxes, kind="bounty", matcher=vision.matcher, equip_tiers=vision._equip_tiers, option_cls=RewardOptionReading,
    )
    assert res.layout == "coop_2x3"
    assert res.confirm_point == (315, 312)
    assert len(res.all_options) == 6
    assert len(res.selectable_options) == 6

    # 3) locate_decision_card_by_meta：联机 ROI 覆及 y=634 下排确认键，且 2 字短名（新硎/灼藤）可走双行精确描述定位并保留 V834-4 置灰过滤
    blank = np.full((720, 1280, 3), 24, dtype=np.uint8)
    seen_rois: list[PixelRect] = []
    short_boxes = [
        OcrBox("悬赏·频次III", 580, 420, 110, 24, 0.92),  # 阶数误读成 III（协议为 II）
        OcrBox("为自身接下来两场作战添加1只新", 520, 492, 240, 18, 0.99),
        OcrBox("硎，将其击倒者获得2资金", 522, 516, 210, 18, 0.99),
        OcrBox("☑确认选择", 585, 620, 110, 28, 0.99),  # cy = 634 = 0.88h
    ]

    def _spy_ocr(_im, rect: PixelRect):
        seen_rois.append(rect)
        return [b for b in short_boxes if rect.x <= b.cx < rect.x + rect.w and rect.y <= b.cy < rect.y + rect.h]

    vis_short = StrongholdVision(geo, data_dir, ocr_fn=_spy_ocr)
    target_short = [{
        "opt_idx": 4, "kind": "bounty", "name": "悬赏·频次II", "coin": 2,
        "desc": "为自身接下来两场作战添加1只新硎，将其击倒者获得2资金",
    }]
    loc = vis_short.locate_decision_card_by_meta(None, blank, target_short, coop_mode=True)
    assert seen_rois and seen_rois[0].y + seen_rois[0].h >= 680
    assert loc["confirm_point"] == (640, 634)
    assert loc["matched"] is not None
    assert loc["matched"]["opt_idx"] == 4 and loc["matched"]["match_mode"] == "desc_two_lines"

    # 若该短名双行卡带有「已被选择」，仍被 V834-4 过滤掉不误点
    taken_short_boxes = short_boxes + [OcrBox("已被选择", 590, 395, 80, 22, 0.99)]
    vis_short_taken = StrongholdVision(geo, data_dir, ocr_fn=_spatial_ocr(taken_short_boxes))
    loc_taken = vis_short_taken.locate_decision_card_by_meta(None, blank, target_short, coop_mode=True)
    assert loc_taken["matched"] is None


# =====================================================================
# 15. 可露希尔主题皮肤（closure）玫红「准备就绪」快速检测与抓包主题同步
# =====================================================================


def test_closure_pink_ready_button_fast_and_theme_sync():
    from agent.packet_fast import BackgroundPacketBridge

    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vis = StrongholdVision(geo, data_dir)
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)

    # 1) 顶部可露希尔深蓝装饰条 -> detect_shop_theme == "closure"
    img[10:65, 440:840] = (200, 120, 60)  # BGR: B > R+35, B > G+20
    assert vis.detect_shop_theme(img) == "closure"

    # 2) 右上角填充实机可露希尔玫红「准备就绪」按钮（BGR ≈ (84, 42, 195), HSV H≈172）
    pt = geo.ready_btn(1280, 720, 1.0)
    cv2.rectangle(img, (pt.x - 60, pt.y - 16), (pt.x + 48, pt.y + 16), (84, 42, 195), -1)
    # 展开商店黄色刷新按钮
    rp = geo.refresh_btn(1280, 720, 1.0)
    cv2.rectangle(img, (rp.x - 80, rp.y - 16), (rp.x + 40, rp.y + 18), (30, 210, 240), -1)

    assert vis.has_ready_button_fast(img) is True
    assert vis.is_rest_ui_ready_fast(img) == (True, True)

    # 3) 纯红色告警色（H≈0, BGR=(20, 20, 220)）不应误判为可露希尔玫红按钮
    red_img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    cv2.rectangle(red_img, (pt.x - 60, pt.y - 16), (pt.x + 48, pt.y + 16), (20, 20, 220), -1)
    assert vis.has_ready_button_fast(red_img) is False

    # 4) 战斗顶栏激活时即使右上角有玫红噪点也不得放行
    vis._closure_battle_banner = lambda _im: True
    assert vis.has_ready_button_fast(img) is False
    vis._closure_battle_banner = lambda _im: False

    # 5) BackgroundPacketBridge.check_client_ui_gate 命中可露希尔帧时同步 state.theme == "closure"
    src = Mock()
    owner = Mock(geo=geo)
    bridge = BackgroundPacketBridge(src, owner=owner)
    bridge.pf.state.round_num = 1
    bridge.pf.state.theme = "terminal"
    ok, reason = bridge.check_client_ui_gate(img, vis, k=1.0)
    assert ok is True and reason == "ui_and_shop_ready"
    assert bridge.pf.state.theme == "closure"
