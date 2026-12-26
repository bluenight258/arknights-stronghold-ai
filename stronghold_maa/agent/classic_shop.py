"""经典主题（terminal）的企鹅面板、升级牌、价签与售罄标记。"""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .geometry import PixelRect, StrongholdGeometry


def panel_scale(image: np.ndarray, geo: StrongholdGeometry, *, full_frame: bool = False) -> float | None:
    """用右下角青色细框的三条边区分 90% 和 100% UI。纯色块和其他皮肤不命中。"""
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    x, y, vw, vh = (0, 0, w, h) if full_frame else geo.resolve_viewport(w, h)
    side = round(300 * geo.base_scale(vw, vh))
    if side < 64 or side > min(vw, vh):
        return None
    corner = image[y + vh - side:y + vh, x + vw - side:x + vw, :3]
    b, g, r = cv2.split(cv2.resize(corner, (300, 300)).astype(np.int16))
    teal = (g > r + 18) & (b > r + 15) & (g > b - 10) & (g > 60)
    columns = teal[83:235].mean(axis=0)
    if (columns[285:297].max() < 0.75 or teal[264:295, 90:247].mean(axis=1).max() < 0.75
            or teal[82:220, 90:247].mean() > 0.25):
        return None
    large = columns[24:35].max() >= 0.75
    small = columns[51:61].max() >= 0.75
    if large == small:
        return None
    return 1.0 if large else 0.9


def collapsed_badge(image: np.ndarray, geo: StrongholdGeometry) -> bool:
    """经典皮肤收起时，右下角企鹅框左缘有独立的 LEVEL 小方框，可能没有「展开」字样。"""
    k = panel_scale(image, geo)
    if not k:
        return False
    h, w = image.shape[:2]
    vx, vy, vw, vh = geo.resolve_viewport(w, h)
    scale = min(vw / 1280, vh / 720) * k
    right, bottom = vx + vw, vy + vh
    patch = image[bottom-round(158*scale):bottom-round(75*scale),
                  right-round(211*scale):right-round(125*scale), :3]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(cv2.resize(patch, (86, 83)), cv2.COLOR_BGR2HSV)
    teal = cv2.inRange(hsv, (76, 96, 90), (105, 255, 255)) > 0
    # Check the four edges and the separated lettering inside. A blank
    # control, the edge of a card, and a solid teal overlay all fail.
    rows, cols = teal[:, 17:69].mean(axis=1), teal[19:57, :].mean(axis=0)
    return bool(min(rows[5:18].max(), rows[63:77].max(),
                    cols[1:18].max(), cols[68:82].max()) >= .76
                and .04 <= teal[16:24, 20:63].mean() <= .70
                and .025 <= teal[25:52, 20:62].mean() <= .76)


def read_level(image: np.ndarray, ux: int, bottom: int, scale: float) -> int | None:
    """仅在 LEVEL 下方匹配居中的 I 和 V。确认升级时这里显示的是下一级。"""
    left, right = round(ux - 51 * scale), round(ux + 51 * scale)
    y1, y2 = round(bottom - 190 * scale), round(bottom - 122 * scale)
    if not (0 <= left < right <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        return None
    gray = cv2.cvtColor(image[y1:y2, left:right], cv2.COLOR_BGR2GRAY)
    glyph = cv2.resize(gray, (102, 68))
    if np.ptp(glyph) < 55:
        return None
    _, ink = cv2.threshold(glyph, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = sorted(cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50)
    if not 1 <= len(parts) <= 3:
        return None
    right_edge = parts[-1][0] + parts[-1][2]
    if abs((parts[0][0] + right_edge) / 2 - 51) > 6:
        return None
    roman = ""
    for x, y, width, height in parts:
        if not 42 <= height <= 52 or not 6 <= y <= 15:
            return None
        mask = ink[y:y + height, x:x + width] > 0
        if 9 <= width <= 14 and mask.mean() >= 0.85:
            roman += "I"
        elif (42 <= width <= 52 and 0.32 <= mask.mean() <= 0.68
              and mask[:10, 19:24].mean() < 0.1 and mask[-10:, 19:24].mean() > 0.85):
            roman += "V"
        else:
            return None
    return {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}.get(roman)


def infer_upgrade_column(image: np.ndarray, cards: list[PixelRect], bottom: int,
                         scale: float, *, pending: bool = False) -> tuple[int, int] | None:
    """文字锚点漏读时，要求唯一的居中罗马字形与实际可见格数一致。"""
    hits = []
    for first in (0, 1, 2):
        card = cards[first]
        ux = round(card.center.x - card.w * 192 / 208)
        number = read_level(image, ux, bottom, scale)
        if number is None:
            continue
        current = number - int(pending)
        if current > 0 and first == (2 if current == 1 else 1 if current <= 3 else 0):
            hits.append((ux, number))
    return hits[0] if len(hits) == 1 else None


def first_round_badge(image: np.ndarray, x: int, cy: float, scale: float) -> bool:
    """回合字样右侧的灰底小牌。仅区分细竖的 1 和顶端带横的 7。"""
    left, top = round(x + 25 * scale), round(cy - 15 * scale)
    tile = image[max(0, top):round(cy + 15 * scale), left:round(x + 83 * scale)]
    if not tile.size:
        return False
    gray = cv2.cvtColor(cv2.resize(tile, (116, 60), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    if np.ptp(gray) < 65:
        return False
    _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    bx, by, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if not (63 <= w <= 76 and 31 <= h <= 40 and 5 <= by <= 22 and 10 <= bx <= 34):
        return False
    ink = (light[by + 2:by + h - 2, bx + 3:bx + w - 3] == 0).astype(np.uint8)
    dx, dy, dw, dh = cv2.boundingRect(ink)
    if not (8 <= dw <= 14 and 23 <= dh <= 32 and abs(dx + dw / 2 - (w - 6) / 2) <= 4):
        return False
    glyph = ink[dy:dy + dh, dx:dx + dw]
    return bool(110 <= glyph.sum() <= 220 and glyph[:, -5:].mean(axis=0).max() >= 0.82)


def dim_zero_balance(crop: np.ndarray) -> bool:
    """拖动干员时遮罩压暗整块 HUD，用金色比例检验孤立的空心零。"""
    if not crop.size or min(crop.shape[:2]) < 14:
        return False
    b, g, r = cv2.split(cv2.resize(crop, (140, 60), interpolation=cv2.INTER_CUBIC).astype(np.int16))
    gold = (r > 83) & (g > 59) & (r > 1.45 * b) & (g > 1.5 * b) & (g < r)
    return _single_zero(gold.astype(np.uint8), 0.25, min_hole=0.68, min_area=0.46)


def is_zero_balance(crop: np.ndarray) -> bool:
    """单个 0 是空心金环。排除币框、两位数以及 6/8/9 的小孔。"""
    h, w = crop.shape[:2]
    if w < 30 or h < 14:
        return False
    mask = cv2.inRange(crop, (0, 108, 180), (145, 255, 255))
    return _single_zero(mask, 0.25)


def zero_deploy_count(crop: np.ndarray) -> bool:
    """窄框内的白色 0 常被读成 O。仅接受一个居中空心环，排除 6/8/9。"""
    if crop.size == 0 or min(crop.shape[:2]) < 10:
        return False
    patch = cv2.resize(crop, (90, 75), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if np.ptp(gray) < 80:
        return False
    level, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if _single_zero(mask, 0.41, min_hole=0.65, min_area=0.39):
        return True
    # 小图经两次缩放后，字的灰边会填入中孔。只复核白色笔画主体，孔的形状要求保持一致。
    core = gray > level + 0.22 * (gray.max() - level)
    return _single_zero(core.astype(np.uint8), 0.41, min_hole=0.65, min_area=0.39)


def _single_zero(mask: np.ndarray, center: float, *, min_hole=0.73, min_area=0.50) -> bool:
    h, w = mask.shape
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    digits = []
    for i, contour in enumerate(contours):
        x, y, cw, ch = cv2.boundingRect(contour)
        if (tree[0, i, 3] < 0 and 0.35 * h <= ch <= 0.75 * h
                and 0 < y and y + ch < h and x + cw < w):
            digits.append((i, x, y, cw, ch))
    if len(digits) != 1:
        return False
    i, x, outer_y, cw, ch = digits[0]
    child = tree[0, i, 2]
    if (abs((x + cw / 2) / w - center) > 0.05 or not 0.73 <= cw / ch <= 1.02
            or child < 0 or tree[0, child, 0] >= 0):
        return False
    _, inner_y, _, inner_h = cv2.boundingRect(contours[child])
    return (inner_h >= min_hole * ch and abs(inner_y + inner_h / 2 - outer_y - ch / 2) < 0.1 * ch
            and cv2.contourArea(contours[child]) > min_area * cv2.contourArea(contours[i]))


TAG_PITCH = 124


def _part(rect: PixelRect, x: float, y: float, width: float, height: float) -> PixelRect:
    """Relative to the measured parent, including user calibration and letterboxing."""
    return type(rect)(rect.x + round(rect.w * x), rect.y + round(rect.h * y),
                      max(1, round(rect.w * width)), max(1, round(rect.h * height)))


def name_rect(card: PixelRect) -> PixelRect:
    # 头像下方一行正文。避开左侧职业图标、右下角雪花及上一行羁绊。
    return _part(card, 0.182, 0.798, 0.714, 0.123)


def confirm_rect(card: PixelRect) -> PixelRect:
    # 按钮文字居中，左右为半透明职业图标和卡名，宽框会多读一个字。
    return _part(card, 0.20, 0.76, 0.60, 0.20)


def price_rect(card: PixelRect, bottom: int, scale: float) -> PixelRect:
    # 保留面板原始亚像素坐标，手动校准后则随格子的实际宽高缩放。
    cx = card.center.x
    radius = 11 * scale if card.w == round(208 * scale) else card.w * 11 / 208
    # 先取整半径，避免 5.5 px 半径在平移后因奇偶舍入从 10 px 跳到 12 px。
    half_width = max(1, round(radius))
    height = (round(bottom - 242 * scale) - round(bottom - 266 * scale)
              if card.h == round(252 * scale) else round(card.h * 24 / 252))
    return type(card)(cx - half_width, card.y, 2 * half_width, max(1, height))


def deploy_count_rect(controls: PixelRect) -> PixelRect:
    return _part(controls, 285 / 316, 8 / 156, 30 / 316, 25 / 156)


def refresh_cost_rect(controls: PixelRect) -> PixelRect:
    return _part(controls, 221 / 316, 51 / 156, 21 / 316, 24 / 156)


def frozen_name_patch(label: np.ndarray) -> np.ndarray | None:
    """只复读有冰蓝遮罩的整行。去掉逐行底色、下沿雪花，给 OCR 留出文字边距。"""
    h, w = label.shape[:2]
    if h < 10 or w < 40 or label.ndim != 3 or label.shape[2] < 3:
        return None
    blue, _, red = np.median(label[:, :, :3], axis=(0, 1))
    if blue < 120 or blue - red < 45:
        return None
    band = label[:round(h * .9), :, 0].astype(np.float32)
    band -= np.percentile(band, 15, axis=1)[:, None]
    lo, hi = np.percentile(band, [12, 96])
    if hi - lo < 12:
        return None
    clean = np.clip((band - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
    patch = cv2.resize(clean, (294, 54), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(patch, 10, 10, 15, 15, cv2.BORDER_CONSTANT, value=int(np.median(patch)))
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def single_glyph_patch(label: np.ndarray) -> np.ndarray | None:
    """仅首字有笔画且第二字为空才截取单字，避免把长名字截成另一张卡。"""
    h, w = label.shape[:2]
    if h < 10 or w < 40:
        return None
    red = label[:, :, 2].astype(np.float32)
    ink = red - np.percentile(red, 18, axis=1)[:, None]
    first = ink[:, :round(w * 0.17)]
    second = ink[:, round(w * 0.19):round(w * 0.33)]
    strength = np.percentile(first, 97)
    if strength < 24 or np.percentile(second, 97) >= strength * 0.64:
        return None
    # 冻结遮罩以蓝色为主，分行去掉红通道的底色，压低贯穿卡底的亮边。
    crop = label[round(h * 0.05):, :round(w * 0.22)]
    red = cv2.resize(crop, (75, 66), interpolation=cv2.INTER_CUBIC)[:, :, 2].astype(np.float32)
    clean = np.clip((red - np.percentile(red, 18, axis=1)[:, None]) * 5, 0, 255)
    return cv2.cvtColor(clean.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def moving_offer_prices(image: np.ndarray, cards: list[PixelRect]) -> bool:
    """Three gold-tinted zero tags sliding in together. This can only defer input."""
    if len(cards) != 6 or image.ndim != 3 or image.shape[2] < 3:
        return False
    offsets = []
    for card in cards[3:]:
        # While the drawer is opening, each price is right of its final card centre.
        x0 = card.center.x - round(card.w * .13)
        y0 = card.y - round(card.h * .06)
        w, h = round(card.w * .42), round(card.h * .21)
        if (x0 < 0 or y0 < 0 or min(w, h) < 12
                or x0 + w > image.shape[1] or y0 + h > image.shape[0]):
            return False
        tile = image[y0:y0 + h, x0:x0 + w, :3]
        b, g, r = cv2.split(tile.astype(np.int16))
        gold = (r > b + 75) & (r > g + 25) & (r > 190) & (g > 90)
        if gold.mean() < .085:
            return False
        green = (g > 130) & (g >= r - 10) & (g > b + 8)
        contours, tree = cv2.findContours(green.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        rings = []
        for i, contour in enumerate(contours):
            child = tree[0, i, 2]
            if child < 0 or tree[0, i, 3] >= 0 or tree[0, child, 0] >= 0:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            if not (.13 * w <= cw <= .28 * w and .29 * h <= ch <= .51 * h and .68 <= cw / ch <= 1.1):
                continue
            cx, cy = x + cw / 2, y + ch / 2
            if not (.26 * w <= cx <= .74 * w and .34 * h <= cy <= .82 * h):
                continue
            _, inner_top, _, inner_h = cv2.boundingRect(contours[child])
            if (inner_h >= .62 * ch and abs(inner_top + inner_h / 2 - cy) <= .15 * ch
                    and cv2.contourArea(contours[child]) >= .36 * cv2.contourArea(contour)):
                rings.append(((x0 + cx - card.center.x) / card.w, (y0 + cy - card.y) / card.h))
        if len(rings) != 1:
            return False
        offsets.append(rings[0])
    dx, dy = zip(*offsets)
    return (.025 <= min(dx) and max(dx) < .17
            and max(dx) - min(dx) < .026 and max(dy) - min(dy) < .018)


def free_pick(strip: np.ndarray) -> bool:
    """无标题晋升三选一的右三张都是青色 0 金。单张打折卡和左侧有货时不成立。"""
    return _free_tags(strip, 3)


def _free_tags(strip: np.ndarray, count: int) -> bool:
    start = 7 - count
    # 左边空格仍会截到斜纹和升级牌的圆边。只检查价签中部是否有数字笔画。
    for patch in np.hsplit(strip[:, TAG_PITCH:start * TAG_PITCH], start - 1):
        middle = patch[17:50, TAG_PITCH // 2 - 10:TAG_PITCH // 2 + 10]
        if np.count_nonzero(middle.max(axis=2) >= 135) >= 12:
            return False
    for patch in np.hsplit(strip[:, start * TAG_PITCH:], count):
        if not _zero_price_tag(patch):
            return False
    return True


def _zero_price_tag(patch: np.ndarray) -> bool:
    b, g, r = cv2.split(patch.astype(np.int16))
    mask = (b > r + 55) & (g > r + 65) & (g > 150)
    if _single_zero(mask.astype(np.uint8), 0.5):
        return True
    # JPEG 色度采样会切断青色数字边缘。要求足量的原色笔画，再复核完整空心环。
    if np.count_nonzero(mask) < 150:
        return False
    edge = (b > r + 28) & (g > r + 42) & (g > 145)
    if not _single_zero(edge.astype(np.uint8), 0.5):
        return False
    return True


def coupon_slots(strip: np.ndarray) -> frozenset[int]:
    """精锐促销券的青色零价签。首件领取后空格不一定在最左边。"""
    if (not isinstance(strip, np.ndarray) or strip.ndim != 3 or strip.shape[0] < 50
            or strip.shape[1:] != (7 * TAG_PITCH, 3)):
        return frozenset()
    free = set()
    for slot, patch in enumerate(np.hsplit(strip[:, TAG_PITCH:], 6)):
        if _zero_price_tag(patch):
            free.add(slot)
        else:
            # 余下的一个格子必须空白，不能是付费列或尚在移动的价签。
            middle = patch[17:50, TAG_PITCH // 2 - 10:TAG_PITCH // 2 + 10]
            if slot != len(free) or np.count_nonzero(middle.max(axis=2) >= 135) >= 12:
                return frozenset()
    return frozenset(free) if len(free) >= 5 else frozenset()


def short_free_pick(image: np.ndarray, cards: list[PixelRect], controls: PixelRect,
                    strip: np.ndarray) -> int:
    """寻呼模块候选不足三张时，核对右侧零价、前两格空槽及两个禁用按钮。"""
    count = next((n for n in (1, 2) if _free_tags(strip, n)), 0)
    if not count or len(cards) != 6:
        return 0

    def tile(rect: PixelRect, size: tuple[int, int]) -> np.ndarray | None:
        if (min(rect.x, rect.y) < 0 or min(rect.w, rect.h) <= 0
                or rect.x + rect.w > image.shape[1] or rect.y + rect.h > image.shape[0]):
            return None
        roi = image[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
        return cv2.resize(roi, size, interpolation=cv2.INTER_AREA)

    buttons = tile(controls, (316, 156))
    if buttons is None:
        return 0
    # 画面里 FREE 次数和升级费用都可能还在。只看冻结、刷新按钮的底色及文字。
    for x in (20, 178):
        lo, mid, hi = np.percentile(buttons[78:106, x:x + 110].max(axis=2), (10, 50, 90))
        if not (85 <= mid <= 155 and hi <= 174 and mid - lo > 38):
            return 0
    for rect in cards[4-count:6-count]:
        empty = tile(rect, (116, 144))
        if empty is None or not is_empty(empty):
            return 0
    return count


def tag_strip(image: np.ndarray, cards: list[PixelRect], ux: int | None,
              bottom: int, scale: float) -> np.ndarray:
    """发灰或冻结的卡仍有价签。隔开数字后批量 OCR，左起为升级费、0～5 号槽。"""
    strip = np.zeros((66, 7 * TAG_PITCH, 3), np.uint8)
    centers = [ux] + [r.center.x for r in cards]
    for index, cx in enumerate(centers):
        if cx is None or (index and ux is not None and cx <= ux + 65 * scale):
            continue
        radius = 11 if index else 16
        if index:
            rect = price_rect(cards[index - 1], bottom, scale)
            x1, x2, y1, y2 = rect.x, rect.x + rect.w, rect.y, rect.y + rect.h
        else:
            cy = bottom - 253 * scale
            x1, x2 = round(cx - radius * scale), round(cx + radius * scale)
            y1, y2 = round(cy - 12 * scale), round(cy + 12 * scale)
        if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
            continue
        patch = image[y1:y2, x1:x2]
        # 空槽的斜纹与纯色遮罩不得送入识别器。
        if patch.max() < 135 or np.ptp(patch.max(axis=2)) < 70:
            continue
        center = index * TAG_PITCH + TAG_PITCH // 2
        strip[9:57, center - 2 * radius:center + 2 * radius] = cv2.resize(
            patch, (4 * radius, 48), interpolation=cv2.INTER_CUBIC,
        )
    return strip


def is_empty(tile: np.ndarray) -> bool:
    """116×144 标准卡框。空槽应有居中的 [NO INFO] 细字，且没有价签、头像和卡名。"""
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    # 避开顶边 0..2 行可能透出的亮色地图石砖反光，价签数字本体位于 y=3..16。
    if (gray[3:17, 44:72].max() >= 135 or gray[101:133, 10:106].max() >= 78
            or gray[18:58, 10:106].max() >= 105):
        return False
    label = gray[58:84, 24:92]
    ink = label > float(np.median(label)) + 24
    x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
    return bool(39 <= w <= 54 and 5 <= h <= 11 and abs(x + w / 2 - 34) <= 5
                and abs(y + h / 2 - 13) <= 4 and 32 <= ink.sum() <= 175
                and all(part.any() for part in np.array_split(ink[:, x:x+w], 4, axis=1)))
