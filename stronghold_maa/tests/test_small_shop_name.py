"""低分辨率商店只在原卡框内确认双字候选，不能凭复读生成商品。"""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent import classic_shop
from agent.geometry import PixelRect, StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, StrongholdVision


@pytest.fixture
def vision():
    root = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(root, roi_config_path=None), root)


def label():
    frame = np.full((210, 205, 3), 27, np.uint8)
    card = PixelRect(34, 22, 116, 138)
    rect = classic_shop.name_rect(card)
    frame[rect.y + 4:rect.y + 15, rect.x + 7:rect.x + 38:4] = 212
    return frame, card


@pytest.mark.parametrize("name", ["青枳", "慕斯", "空弦"])
def test_same_name_once_in_same_frame(vision, name):
    frame, card = label()
    orig = frame.copy()
    vision._run_ocr = Mock(return_value=[OcrBox(name, 18, 5, 112, 46, .892)])
    ctx = object()
    assert vision._confirm_small_classic_name(ctx, frame, card, name, .76) == .892
    vision._run_ocr.assert_called_once()
    actual, crop, roi = vision._run_ocr.call_args.args
    assert actual is ctx and roi == PixelRect(0, 0, 337, 69)
    assert crop.shape == (69, 337, 3) and set(np.unique(crop)) == {0, 255}
    assert np.array_equal(frame, orig)


@pytest.mark.parametrize("texts", [
    [], [("青", .97), ("枳", .99)], [("青枳", .96), ("空弦", .92)],
    [("青积", .98)], [("青枳I", .99)], [("青枳!", .98)],
    [("青枳", .849)], [("青枳", float("nan"))], [("青枳", 1.1)], [("空弦", .98)],
])
def test_never_upgrade_a_guess_on_ambiguous_output(vision, texts):
    frame, card = label()
    vision._run_ocr = Mock(return_value=[OcrBox(t, 20, 4, 105, 56, score) for t, score in texts])
    assert vision._confirm_small_classic_name(object(), frame, card, "青枳", .794) == .794
    vision._run_ocr.assert_called_once()


@pytest.mark.parametrize("case", [
    "custom", "no_context", "confident", "weak", "empty", "single", "long", "big",
    "tiny", "wide", "clipped", "blank", "gray", "float",
])
def test_do_not_spend_a_read_without_a_usable_small_label(vision, case):
    frame, card = label()
    confidence = {"confident": .85, "weak": .69}.get(case, .794)
    name = {"empty": "", "single": "令", "long": "艾雅法拉"}.get(case, "青枳")
    ctx = None if case == "no_context" else object()
    if case == "custom":
        vision._custom_ocr_fn = Mock()
    if case in ("big", "tiny", "wide"):
        card = PixelRect(34, 22, 210 if case == "wide" else 116, {"big": 185, "tiny": 84}.get(case, 138))
    if case == "clipped":
        frame = frame[:, :90]
    if case == "gray":
        frame = frame[:, :, 1]
    if case == "float":
        frame = frame.astype(np.float32)
    if case == "blank":
        frame.fill(37)
    vision._run_ocr = Mock()
    assert vision._confirm_small_classic_name(ctx, frame, card, name, confidence) == confidence
    vision._run_ocr.assert_not_called()


@pytest.mark.parametrize("score,price,read,uncertain", [
    (.794, 3, "青枳", False), (.794, 3, "慕斯", True), (.794, 3, None, True),
    (.794, None, None, True), (.91, 3, None, False), (.69, 3, None, True),
])
def test_read_state_keeps_price_slot_and_tap_even_after_a_retry(vision, score, price, read, uncertain):
    frame = np.full((540, 960, 3), 35, np.uint8)
    cv2.rectangle(frame, (825, 389), (956, 535), (153, 174, 31), 2)
    geo = vision.geo
    geo.update_viewport_from_image(frame, k=.75)
    slots = {1: "青枳", 2: "慕斯"}
    labels = [OcrBox("LEVEL", 28, 387, 40, 12)]
    for i, x in enumerate((153, 275, 396, 518, 639, 761)):
        cv2.rectangle(frame, (x - 58, 392), (x + 58, 533), (153, 174, 31), 2)
        if i in slots:
            frame[505:517, x - 32:x - 3:4] = 212
            labels.append(OcrBox(slots[i], x - 32, 505, 32, 11, score if i == 1 else .96))

    def recognize(ctx, img, rect):
        if img is frame:
            if rect == geo.roi_top_banner(960, 540):
                return [OcrBox("回合 14 休息一下", 410, 8, 140, 19)]
            if rect == geo.roi_collapse_label(960, 540):
                return [OcrBox("收起", 870, 500, 44, 20)]
            if rect == geo.roi_shop_strip(960, 540):
                return labels
        elif img.shape == (69, 337, 3) and np.all((img == 0) | (img == 255)):
            binary_reads.append(1)
            return [] if read is None else [OcrBox(read, 18, 5, 112, 46, .892)]
        return []

    binary_reads = []
    vision._run_ocr = recognize
    vision._classic_prices = Mock(return_value=({2: 2} if price is None else {1: price, 2: 2}))
    state = vision.read_state(object(), frame, k=.75, read_shop=True, read_covenants=False)
    assert state.shop_expanded and not state.in_promo_pick
    assert {i: c.name for i, c in state.shop_cards.items()} == slots
    assert len(binary_reads) == int(.70 <= score < .85 and price is not None)
    card = state.shop_cards[1]
    assert card.price == price and card.uncertain is uncertain and card.kind == "operator"
    assert card.confidence == pytest.approx(.892 if read == "青枳" else score)
    assert state.shop_cards[2].price == 2 and not state.shop_cards[2].uncertain
    assert (1 in state.uncertain_shop_slots) is uncertain
    assert 2 not in state.uncertain_shop_slots
    # 其余有边框但看不清的格子，仍然不能凭邻卡补出商品。
    assert all(not state.shop_slot_visuals[i]["name"] for i in state.uncertain_shop_slots if i != 1)
    assert state.shop_slot_visuals[1]["uncertain"] is uncertain
    # 独立取合成图的物理卡框中心。960 是画面宽度，游戏内 UI 比例是 100%。
    assert classic_shop.panel_scale(frame, geo) == 1.
    assert card.tap_point == pytest.approx((275, 482), abs=2)
