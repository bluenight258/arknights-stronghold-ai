"""16:9 合成游戏截图与结构化 OcrBox 工厂（严格对齐 StrongholdGeometry 与 2.8.01 视觉规格）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from .harness import RL_DATA_DIR, ensure_maa_import_paths

ensure_maa_import_paths()
from agent.geometry import PixelRect, StrongholdGeometry  # noqa: E402
from agent.vision import OcrBox  # noqa: E402


@dataclass
class SceneSpec:
    """描述一帧 16:9 游戏画面及其可公开观测的像素/文字元素。"""

    width: int = 1280
    height: int = 720
    ui_scale: float = 1.0
    theme: str = "terminal"  # "terminal" | "closure" | "ursus"
    round_text: str = "回合 1 休整期"
    ready_text: str = "准备就绪"
    money_text: str = "10"
    level_roman: str = "I"
    upgrade_cost_text: str = "5"
    upgrade_pending: bool = False
    max_level: bool = False
    frozen: bool = False
    free_refreshes: int = 0
    refresh_cost: int = 2
    remaining_deploy: int | None = 3
    shop_expanded: bool = True
    hand_full: bool = False
    bench_occupied: list[int] = field(default_factory=list)
    bench_occlude_equip: bool = False
    equip_occupied: list[int] = field(default_factory=list)
    hp_value: int | None = None
    hp_occluded: bool = False
    covenant_layers: dict[str, int] = field(default_factory=dict)
    covenant_coop_noise: bool = False
    # list of (slot, name, price, badges)
    shop_items: list[tuple[int, str, int | None, list[str]]] = field(default_factory=list)
    # 详情栏元素
    detail_visible: bool = False
    detail_blue_bar: bool = True
    detail_city_noise_only: bool = False
    detail_title: str = ""
    detail_lv_text: str = ""
    detail_desc_lines: list[str] = field(default_factory=list)
    detail_badges: list[str] = field(default_factory=list)
    detail_diff_mode: bool = True  # False 时仅绘左栏固定小标题，模拟差分极小兜底
    # 策略选策 / Ban 表 / 奖励弹窗额外文本
    extra_boxes: list[OcrBox] = field(default_factory=list)


def _geo() -> StrongholdGeometry:
    return StrongholdGeometry(RL_DATA_DIR)


def draw_theme_header(img: np.ndarray, theme: str = "terminal") -> None:
    """在顶部主题采样区 [420, 0, 440, 57] (@720p) 绘制对应主题色像素。"""
    h, w = img.shape[:2]
    sx = w / 1280.0
    sy = h / 720.0
    x1, x2 = int(420 * sx), int(860 * sx)
    y1, y2 = 0, int(57 * sy)
    if theme == "closure":
        # B > R + 35, B > G + 20, B > 90
        img[y1:y2, x1:x2] = (210, 110, 40)
    elif theme == "ursus":
        # R > 1.35 * G
        img[y1:y2, x1:x2] = (35, 80, 210)
    else:
        # terminal 青绿 G > R + 25
        img[y1:y2, x1:x2] = (110, 185, 65)


def draw_hp_tower_and_digits(img: np.ndarray, hp: int, *, occluded: bool = False) -> None:
    """在 [748, 16, 58, 28] (@720p) 绘制青色小塔与生命值数字像素。"""
    h, w = img.shape[:2]
    sx, sy = w / 1280.0, h / 720.0
    if occluded:
        # 暗化/弹窗遮挡
        img[int(12 * sy) : int(50 * sy), int(742 * sx) : int(820 * sx)] = (18, 18, 22)
        return
    # 青色塔：HSV H∈[80,103], S≥140, V≥125，高 10..23px 宽 5..17px
    tx1, ty1 = int(754 * sx), int(20 * sy)
    tx2, ty2 = tx1 + max(6, int(10 * sx)), ty1 + max(12, int(18 * sy))
    img[ty1:ty2, tx1:tx2] = (220, 200, 20)
    cv2.putText(
        img,
        str(hp),
        (int(770 * sx), int(39 * sy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65 * sy,
        (245, 245, 245),
        2,
    )


def draw_covenant_bar(img: np.ndarray, layers: dict[str, int]) -> None:
    """在 [360, 47, 573, 83] (@720p) 绘制盟约蓝环 (B>100, B>1.4R, B>1.05G)。"""
    h, w = img.shape[:2]
    sx, sy = w / 1280.0, h / 720.0
    for idx, (_cov, cnt) in enumerate(layers.items()):
        cx = int((396 + idx * 72) * sx)
        cy = int(78 * sy)
        if cx >= int(910 * sx):
            break
        cv2.circle(img, (cx, cy), max(10, int(20 * sy)), (215, 115, 35), 4)
        cv2.putText(
            img,
            str(cnt),
            (cx - int(10 * sx), cy + int(5 * sy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5 * sy,
            (250, 250, 250),
            1,
        )


def draw_shop_cards(
    img: np.ndarray,
    geo: StrongholdGeometry,
    slots: list[int],
    *,
    k: float = 1.0,
    theme: str = "terminal",
    frozen: bool = False,
) -> None:
    """绘制商店卡边框与（可选）冻结态半透明蓝色覆层。"""
    h, w = img.shape[:2]
    # 商店条底色
    strip = geo.roi_shop_strip(w, h)
    img[strip.y : strip.y + strip.h, strip.x : strip.x + strip.w] = (18, 22, 28)

    for s in slots:
        rect = geo.shop_card_rect(s, w, h, k, theme=theme)
        x1 = max(0, rect.x)
        y1 = max(0, rect.y)
        x2 = min(w, rect.x + rect.w)
        y2 = min(h, rect.y + rect.h)
        if x2 <= x1 or y2 <= y1:
            continue
        if frozen:
            # 蓝色半透遮罩：B 通道明显抬高
            img[y1:y2, x1:x2] = (195, 110, 45)
        else:
            img[y1:y2, x1:x2] = (68, 72, 80)
        # 卡牌边框高亮以保证左右竖边明暗差 > 24
        cv2.rectangle(img, (x1 + 1, y1 + 1), (x2 - 2, y2 - 2), (210, 195, 150) if not frozen else (240, 175, 85), 2)


def draw_hand_full_banner(img: np.ndarray, geo: StrongholdGeometry, k: float = 1.0) -> None:
    """在整备区满载警示条 ROI 填充高饱和橙色像素，使 is_hand_full 返回 True。"""
    h, w = img.shape[:2]
    rect = geo.roi_hand_full_banner(w, h, k)
    img[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = (15, 130, 240)


def draw_bench_units(
    img: np.ndarray,
    geo: StrongholdGeometry,
    slots: list[int],
    *,
    k: float = 1.0,
    tall_occlusion: bool = False,
) -> None:
    """在整备区 10 格中为指定槽位绘制高边缘纹理小人；tall_occlusion=True 时向上遮挡第 4 行装备区。"""
    h, w = img.shape[:2]
    hand_r = geo.roi_hand_area(w, h, k)
    slot_w = hand_r.w / 10.0
    for s in slots:
        if not (0 <= s < 10):
            continue
        oxs = hand_r.x + int(s * slot_w) + 8
        oxe = hand_r.x + int((s + 1) * slot_w) - 8
        top_y = max(0, int(round(385 * h / 720.0))) if tall_occlusion else (hand_r.y + 6)
        bot_y = hand_r.y + hand_r.h - 6
        for col_x in range(oxs, oxe, 4):
            img[top_y:bot_y, col_x : min(oxe, col_x + 2)] = (235, 220, 40)
            img[top_y:bot_y, min(oxe, col_x + 2) : min(oxe, col_x + 4)] = (20, 20, 20)


def draw_equip_slots(
    img: np.ndarray,
    geo: StrongholdGeometry,
    slots: list[int],
    *,
    shop_expanded: bool = True,
) -> None:
    """在第 4 行装备区 5 格中绘制高对比装备图标纹理。"""
    h, w = img.shape[:2]
    for eq_idx in slots:
        if not (0 <= eq_idx < 5):
            continue
        pt = geo.equip_slot_point(eq_idx, w, h, shop_expanded=shop_expanded)
        x1 = max(0, pt.x - 28)
        x2 = min(w, pt.x + 28)
        y1 = max(0, pt.y - 26)
        y2 = min(h, pt.y + 26)
        for yy in range(y1, y2, 6):
            for xx in range(x1, x2, 6):
                clr = (242, 236, 220) if ((xx + yy) // 6) % 2 == 0 else (24, 24, 30)
                img[yy : min(y2, yy + 6), xx : min(x2, xx + 6)] = clr


def draw_detail_panel(
    img: np.ndarray,
    *,
    blue_bar: bool = True,
    city_noise_only: bool = False,
    diff_mode: bool = True,
) -> None:
    """绘制左栏详情面板及（可选）连续横贯蓝血条。"""
    h, w = img.shape[:2]
    sx, sy = w / 1280.0, h / 720.0
    if diff_mode:
        img[int(140 * sy) : int(480 * sy), 0 : int(415 * sx)] = (32, 38, 48)
    else:
        # 极小左栏静态框（故意使差分像素极少）
        img[int(190 * sy) : int(233 * sy), 0 : int(153 * sx)] = (32, 38, 48)

    if city_noise_only:
        # 非连续零碎蓝色地板噪声（每段宽度 < 70px，不构成 >240px 连续蓝血条）
        for x0 in (20, 145, 270):
            img[int(340 * sy) : int(356 * sy), int(x0 * sx) : int((x0 + 62) * sx)] = (210, 120, 40)
        return

    if blue_bar:
        # 连续蓝色血条：x ∈ [16, 316] (宽 300px > 240px), y ∈ [340, 356] (∈ [293, 427])
        img[int(340 * sy) : int(356 * sy), int(16 * sx) : int(316 * sx)] = (210, 120, 40)


def build_scene_frame_and_boxes(spec: SceneSpec) -> tuple[np.ndarray, list[OcrBox]]:
    """根据 SceneSpec 生成确定性 BGR 合成截图与真实坐标对齐的 OcrBox 列表。"""
    geo = _geo()
    w, h, k = spec.width, spec.height, spec.ui_scale
    sx, sy = w / 1280.0, h / 720.0
    img = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)

    draw_theme_header(img, spec.theme)
    if spec.hp_value is not None or spec.hp_occluded:
        draw_hp_tower_and_digits(img, spec.hp_value or 0, occluded=spec.hp_occluded)
    if spec.covenant_layers:
        draw_covenant_bar(img, spec.covenant_layers)

    boxes: list[OcrBox] = []

    # 顶部回合横幅
    if spec.round_text:
        tb = geo.roi_top_banner(w, h)
        boxes.append(OcrBox(spec.round_text, tb.x + 60, tb.y + 18, 220, 28, 0.99))

    # 右上准备就绪
    if spec.ready_text:
        rb = geo.roi_ready_button(w, h)
        boxes.append(OcrBox(spec.ready_text, rb.x + 48, rb.y + 42, 96, 28, 0.99))

    # HP 数字（紧邻青塔右侧）
    if spec.hp_value is not None and not spec.hp_occluded:
        boxes.append(OcrBox(str(spec.hp_value), int(772 * sx), int(19 * sy), int(34 * sx), int(22 * sy), 0.98))

    # 顶部盟约层数框（对齐 roi_covenant_bar [360, 47, 573, 83] -> 860x125 缩放）
    if spec.covenant_layers:
        for idx, (cov_nm, cov_cnt) in enumerate(spec.covenant_layers.items()):
            cx = int((396 + idx * 72) * sx)
            boxes.append(OcrBox(str(cov_cnt), cx - 12, int(89 * sy), 24, 14, 0.96))
            boxes.append(OcrBox(cov_nm, cx - 22, int(108 * sy), 44, 16, 0.96))
    if spec.covenant_coop_noise:
        boxes.append(OcrBox("叠加盟约禁用", int(585 * sx), int(70 * sy), 110, 22, 0.95))

    # 资金数字
    if spec.money_text:
        mb = geo.roi_money_box(w, h, k)
        boxes.append(OcrBox(spec.money_text, mb.x + 12, mb.y + 8, 36, 26, 0.99))

    # 右侧控制区
    rc = geo.roi_right_controls(w, h, k)
    frz_pt = geo.freeze_btn(w, h, k)
    ref_pt = geo.refresh_btn(w, h, k)
    boxes.append(OcrBox("解冻" if spec.frozen else "冻结", frz_pt.x - 24, frz_pt.y - 12, 48, 24, 0.98))
    if spec.free_refreshes > 0:
        boxes.append(OcrBox(f"免费x{spec.free_refreshes}", ref_pt.x - 30, ref_pt.y - 12, 60, 24, 0.98))
    else:
        boxes.append(OcrBox("刷新", ref_pt.x - 24, ref_pt.y - 12, 48, 24, 0.98))
        boxes.append(OcrBox(str(spec.refresh_cost), ref_pt.x - 10, ref_pt.y - 38, 22, 20, 0.97))
    if spec.remaining_deploy is not None:
        boxes.append(OcrBox(f"剩余可放置角色:{spec.remaining_deploy}", rc.x + 40, rc.y + 20, 175, 24, 0.98))

    # 商店展开态与升级卡/商品卡
    if spec.shop_expanded:
        cl = geo.roi_collapse_label(w, h)
        boxes.append(OcrBox("收起", cl.x + 65, cl.y + 20, 64, 28, 0.99))

        shop_slots_present = [s for s, _nm, _pr, _bd in spec.shop_items]
        draw_shop_cards(img, geo, shop_slots_present, k=k, theme=spec.theme, frozen=spec.frozen)

        # 升级按钮坐标随本数变化（1-2本偏右 ~257px, 3-4本 ~160px, 5-6本 ~77px）
        lv_str = spec.level_roman.upper()
        ux_approx = 77 if lv_str in ("V", "VI") else (160 if lv_str in ("III", "IV") else 257)
        if spec.theme == "closure":
            ux_approx += 6
        ux_px = int(ux_approx * sx)
        boxes.append(OcrBox("LEVEL", ux_px - 22, int(556 * sy), 46, 16, 0.98))
        boxes.append(OcrBox(lv_str, ux_px - 12, int(580 * sy), 28, 24, 0.98))
        if spec.max_level:
            boxes.append(OcrBox("已满级", ux_px - 26, int(622 * sy), 56, 20, 0.98))
        else:
            up_lbl = "确认升级" if spec.upgrade_pending else "升级"
            boxes.append(OcrBox(up_lbl, ux_px - 26, int(622 * sy), 54, 20, 0.98))
            if spec.upgrade_cost_text:
                boxes.append(OcrBox(spec.upgrade_cost_text, ux_px - 10, int(516 * sy), 24, 22, 0.98))

        for slot, name, price, badges in spec.shop_items:
            cr = geo.shop_card_rect(slot, w, h, k, theme=spec.theme)
            if name:
                boxes.append(OcrBox(name, cr.x + 18, cr.y + int(cr.h * 0.74), max(40, cr.w - 36), 24, 0.96))
            if price is not None:
                boxes.append(OcrBox(str(price), cr.x + cr.w - 30, cr.y + 12, 24, 22, 0.97))
            for bi, bd in enumerate(badges):
                boxes.append(OcrBox(bd, cr.x + 12, cr.y + 38 + bi * 22, 72, 18, 0.94))

    # 手牌满条（绘制在商店顶栏之上，防止被商店底色覆盖）
    if spec.hand_full:
        draw_hand_full_banner(img, geo, k)

    # 装备与整备区
    if spec.equip_occupied:
        draw_equip_slots(img, geo, spec.equip_occupied, shop_expanded=spec.shop_expanded)
    if spec.bench_occupied:
        draw_bench_units(img, geo, spec.bench_occupied, k=k, tall_occlusion=spec.bench_occlude_equip)

    # 详情栏
    if spec.detail_visible:
        draw_detail_panel(
            img,
            blue_bar=spec.detail_blue_bar,
            city_noise_only=spec.detail_city_noise_only,
            diff_mode=spec.detail_diff_mode,
        )
        title_r = geo.roi_detail_title(w, h)
        lv_r = geo.roi_detail_level(w, h)
        if spec.detail_title:
            boxes.append(OcrBox(spec.detail_title, title_r.x + 12, title_r.y + 16, min(140, title_r.w - 20), 30, 0.97))
        if spec.detail_lv_text:
            boxes.append(OcrBox(spec.detail_lv_text, lv_r.x + 14, lv_r.y + 12, 32, 24, 0.97))
        for di, bd in enumerate(spec.detail_badges):
            boxes.append(OcrBox(bd, int(16 * sx), int((264 + di * 22) * sy), int(90 * sx), int(18 * sy), 0.95))
        for li, line in enumerate(spec.detail_desc_lines):
            boxes.append(OcrBox(line, int(16 * sx), int((372 + li * 26) * sy), int(260 * sx), int(22 * sy), 0.95))

    if spec.extra_boxes:
        boxes.extend(spec.extra_boxes)

    return img, boxes


def make_roi_ocr_fn(boxes: list[OcrBox]) -> Callable[[np.ndarray, PixelRect], list[OcrBox]]:
    """构造单帧按 ROI 裁剪真实过滤的 OCR 回调。"""

    def _ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        x1, y1 = rect.x, rect.y
        x2, y2 = rect.x + rect.w, rect.y + rect.h
        return [b for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]

    return _ocr


def make_multiframe_ocr_fn(
    mapping: list[tuple[np.ndarray, list[OcrBox]]],
) -> Callable[[np.ndarray, PixelRect], list[OcrBox]]:
    """根据输入帧对象标识或像素均值匹配对应 OcrBox 列表（支持点击前后动态切换帧）。"""

    def _ocr(img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        chosen: list[OcrBox] = mapping[0][1] if mapping else []
        for frame, boxes in mapping:
            if img is frame:
                chosen = boxes
                break
        else:
            best_diff = 1e9
            for frame, boxes in mapping:
                if frame.shape == img.shape:
                    d = float(np.mean(np.abs(frame.astype(np.int16) - img.astype(np.int16))))
                    if d < best_diff:
                        best_diff = d
                        chosen = boxes
        x1, y1 = rect.x, rect.y
        x2, y2 = rect.x + rect.w, rect.y + rect.h
        return [b for b in chosen if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]

    return _ocr
