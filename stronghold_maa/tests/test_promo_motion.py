"""Gold overlay with three moving zero tags must never become an offer or a price."""
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent import classic_shop
from agent.geometry import PixelRect
from agent.vision import OcrBox
from test_classic_shop import _shop, vision
from test_live_guards import game, screen


def draw(frame, cards, dx=(.11, .11, .11), dy=(0., 0., 0.), *, skip=None, solid=False, gold=True):
    for slot, card in enumerate(cards[3:]):
        if slot == skip:
            continue
        x = card.center.x + round(dx[slot] * card.w)
        y = card.y + round((.067 + dy[slot]) * card.h)
        rx, ry = round(card.w * .037), round(card.h * .039)
        if gold:
            cv2.rectangle(frame, (x - 3 * rx, y - 2 * ry), (x + 3 * rx, y + 2 * ry), (19, 153, 220), -1)
        cv2.ellipse(frame, (x, y), (rx, ry), 0, 0, 360, (77, 223, 131), -1)
        if not solid:
            cv2.ellipse(frame, (x, y), (rx - 2, ry - 2), 0, 0, 360, (35, 51, 66), -1)
    return frame


@pytest.mark.parametrize("w,h", [(120, 148), (156, 190), (196, 230), (234, 282)])
@pytest.mark.parametrize("pad", [0, 48])
def test_three_shifted_zero_rings_defer_only_the_transition(w, h, pad):
    cards = [PixelRect(pad + i * w, pad + 40, w, h) for i in range(6)]
    frame = np.full((pad + 2*h, pad + 7*w, 3), 43, np.uint8)
    assert classic_shop.moving_offer_prices(draw(frame, cards), cards)
    image = draw(np.zeros_like(frame), cards, dx=(0., 0., 0.))
    assert not classic_shop.moving_offer_prices(image, cards)


@pytest.mark.parametrize("changes", [
    {"dx": (.16, .03, .1)}, {"dx": (.07, .07, -.01)}, {"dx": (.01, .01, .01)},
    {"dy": (.025, .025, -.006)}, {"solid": True}, {"gold": False},
    {"skip": 0}, {"skip": 1}, {"skip": 2},
])
def test_partial_or_unaligned_prices_are_not_a_motion_signal(changes):
    cards = [PixelRect(i * 160, 520, 156, 190) for i in range(6)]
    full = draw(np.zeros((720, 1280, 3), np.uint8), cards)
    assert classic_shop.moving_offer_prices(full, cards)
    assert not classic_shop.moving_offer_prices(draw(np.zeros_like(full), cards, **changes), cards)


def test_outside_viewport_or_invalid_frame_is_not_evidence():
    cards = [PixelRect(i * 160, 520, 156, 190) for i in range(6)]
    full = draw(np.zeros((720, 1280, 3), np.uint8), cards)
    assert not classic_shop.moving_offer_prices(full, cards[:-1])
    assert not classic_shop.moving_offer_prices(full[:, :900], cards)
    assert not classic_shop.moving_offer_prices(full[:520], cards)
    assert not classic_shop.moving_offer_prices(full[:, :, 1], cards)
    assert not classic_shop.moving_offer_prices(full[:, :, :2], cards)


def test_unstable_panel_never_publishes_a_card_or_converts_a_seven_to_zero(vision):
    f = _shop()
    geo = vision.geo
    geo.update_viewport_from_image(f)
    k = classic_shop.panel_scale(f, geo)
    assert k
    boxes = [geo.shop_card_rect(i, 1280, 720, k) for i in range(6)]
    draw(f, boxes)
    assert classic_shop.moving_offer_prices(f, boxes)

    def read(_, rect):
        if rect == geo.roi_top_banner(1280, 720):
            return [OcrBox("回合6休息一下", 550, 10, 180, 24)]
        if rect == geo.roi_ready_button(1280, 720):
            return [OcrBox("准备就绪", 1140, 90, 100, 26)]
        if rect == geo.roi_collapse_label(1280, 720):
            return [OcrBox("收起", 1150, 660, 60, 22)]
        if rect == geo.roi_shop_strip(1280, 720):
            return [OcrBox("风絮", 675, 665, 44, 22), OcrBox("7", 697, 536, 16, 23)]
        return []

    vision._custom_ocr_fn = read
    vision._classic_prices = Mock(return_value={3: 7})
    st = vision.read_state(object(), f, read_shop=True, read_covenants=False)
    assert st.is_rest_phase and st.shop_expanded and st.round_num == 6
    assert not st.in_promo_pick and not st.shop_cards and not st.shop_slot_visuals
    assert "价签仍在移动" in st.shop_layout_conflict
    vision._classic_prices.assert_not_called()


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_same_round_recheck_replaces_frame_without_touching_shop(game, delay):
    owner, _, device = game
    old = screen(round_num=6, shop_layout_conflict="右侧三张卡的价签仍在移动")
    live = replace(old, in_promo_pick=True, shop_layout_conflict="")
    frame = device.image.copy()
    actor = Mock()
    capture = Mock(return_value=frame)
    owner.vision.read_state = Mock(side_effect=[old]*delay + [live])
    st, image = owner._recheck_ocr_shop(object(), actor, capture, old, device.image, 1.0)
    assert st is live and image is frame and capture.call_count == delay + 1
    assert all(c[0] == "_sleep" for c in actor.mock_calls)
