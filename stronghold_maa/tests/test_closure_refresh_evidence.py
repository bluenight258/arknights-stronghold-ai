"""Closure refresh review with synthetic sold tiles and no input device."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.packet_receipts import PendingReceipt
from agent.vision import OcrBox, StrongholdVision
from test_packet_ocr_review import game, r15
from test_refresh_recovery import _packet, _attempt


def _setup(g, monkeypatch, width=960):
    _packet(g, monkeypatch)
    s = g.pf.state
    s.round_num, s.level, s.money = 7, 4, 5
    cards = [dict(slot=i, name=name, price=price, bought=i in (2, 4),
                  kind="operator" if i else "equipment")
             for i, (name, price) in enumerate(zip(
                 ("多功能补剂", "奥尔佳", "真理", "青枳", "拜松", "泡泡"), (2, 3, 1, 3, 3, 3)))]
    s._apply_shop_list(cards)
    g.receipt = PendingReceipt(s, "refresh")
    after = [dict(c, bought=False) for c in cards]
    after[1]["name"] = "伊桑"
    g.event = r15(632, 4, "伊桑", round_num=7, level=4, seat=1, my_seat=1, shop_cards=after,
                  free_refreshes=0, inventory_observed=True)
    g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append([g.event])
    geo = g.vis.geo = g.actor.geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    h, k = width * 9 // 16, .9
    g.actor.w, g.actor.h, g.actor.k = width, h, k
    image = np.zeros((h, width, 3), np.uint8)
    g.actor.ctrl.post_screencap.return_value.get.return_value = image
    g.vis._crop_rect = StrongholdVision._crop_rect
    # Colour markers for the round (left) and durability (right).
    image[round(15*h/540):round(30*h/540), round(345*width/960):round(388*width/960), 0] = 240
    image[round(15*h/540):round(30*h/540), round(408*width/960):round(433*width/960), 2] = 240
    g.label = OcrBox("回合", 7, 30, 104, 40, .99)
    g.digit = OcrBox("7", 139, 31, 27, 40, .99)

    def recognize(ctx, crop, rect):
        assert crop.shape == (100, 244, 3)
        assert crop[:, :, 0].max() >= 230 and not crop[:, :, 2].any()
        return g.boxes

    g.boxes = [g.digit, g.label]
    g.vis._run_ocr.side_effect = recognize
    g.tiles = {}
    for i in (2, 4):
        rect = geo.shop_card_rect(i, width, h, k, theme="closure")
        tile = g.tiles[i] = image[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
        tile[:round(.28 * rect.h)] = (58, 28, 22)
        tile[round(.3 * rect.h):round(.46 * rect.h),
             round(.3 * rect.w):round(.7 * rect.w)] = (122, 62, 40)
    g.tiles[2][-12:, 40:55] = 255  # pointer at bottom of the slot
    f = s.to_live_screen_state()
    f.theme, f.width, f.height = "closure", width, h
    f.shop_expanded, f.shop_capacity, f.round_num = True, None, None
    f.sold_shop_slots, f.uncertain_shop_slots = [4], [2] if width == 960 else []
    f.shop_cards = {i: c for i, c in f.shop_cards.items() if i not in (2, 4)}
    f.shop_cards[3].price = None
    g.vis.closure_review_prices.return_value = {3: 3}
    center = geo.refresh_btn(width, h, k)
    f.refresh_button_center = center.x, center.y
    g.vis.read_state.side_effect = lambda *args, **kw: deepcopy(f)
    return f


@pytest.mark.parametrize("width", [960, 1280])
def test_round_and_sold_slot_require_three_fresh_reads(game, monkeypatch, width):
    g = game
    frame = _setup(g, monkeypatch, width)
    assert _attempt(g) == (True, False)
    assert g.vis.read_state.call_count == g.vis._run_ocr.call_count == 3
    g.actor.refresh_shop.assert_called_once_with(
        shop_expanded=True, force_pointer=True, button_center=frame.refresh_button_center)
    assert g.receipt.refresh_retry_sent and g.pf.state.money == 4


@pytest.mark.parametrize("fault", [
    "missing_label", "missing_digit", "durability", "weak", "offset", "extra", "vertical",
    "wrong_round", "known_round", "question", "other_skin", "sold_unknown", "blank", "badge",
    "mismatch", "missing_two", "other_uncertain", "changed_name", "changed_price", "missing_price",
    "changed_money", "changed_credit", "already_retried", "ack_only", "late", "last_frame", "no_ack",
])
def test_round_and_sold_tile_never_authorize_an_unsafe_retry(game, monkeypatch, fault):
    g = game
    f = _setup(g, monkeypatch)
    if fault == "missing_label":
        g.boxes = [g.digit]
    elif fault == "missing_digit":
        g.boxes = [g.label]
    elif fault == "extra":
        g.boxes.append(replace(g.digit, text="18", x=211))
    elif fault in ("durability", "weak", "offset", "vertical", "wrong_round"):
        g.boxes[0] = replace(g.digit, **{
            "durability": dict(text="18"), "weak": dict(score=.94), "offset": dict(x=179),
            "vertical": dict(y=50), "wrong_round": dict(text="8"),
        }[fault])
    elif fault == "known_round":
        f.round_num = 8
    elif fault == "question":
        f.is_question_round = True
    elif fault == "other_skin":
        f.theme = "classic"
    elif fault == "sold_unknown":
        f.sold_shop_slots.clear()
    elif fault == "blank":
        g.tiles[2][:] = 0
    elif fault == "badge":
        g.tiles[2][40:85] = 0
    elif fault == "mismatch":
        g.tiles[4][:] = 200
    elif fault == "missing_two":
        del f.shop_cards[1]
    elif fault == "other_uncertain":
        f.uncertain_shop_slots.append(5)
    elif fault == "changed_name":
        f.shop_cards[1].name = "伊桑"
    elif fault == "changed_price":
        g.vis.closure_review_prices.return_value = {3: 4}
    elif fault == "missing_price":
        g.vis.closure_review_prices.return_value = {}
    elif fault == "changed_money":
        f.money -= 1
    elif fault == "changed_credit":
        f.free_refreshes += 1
    elif fault == "already_retried":
        g.receipt.refresh_retry_sent = True
    elif fault == "ack_only":
        g.receipt.refresh_ack_only = True
    elif fault == "no_ack":
        g.actor.refresh_shop.side_effect = None
    else:
        def read(*args, **kw):
            if g.vis.read_state.call_count == 3:
                if fault == "late":
                    g.batches.append([g.event])
                else:
                    g.tiles[2][:] = 0
            return deepcopy(f)

        g.vis.read_state.side_effect = read
    ok, _ = _attempt(g)
    assert ok == (fault == "late")
    assert g.actor.refresh_shop.call_count == int(fault == "no_ack")
    g.retry.assert_not_called()
    if fault in ("known_round", "question", "other_skin", "changed_money", "changed_credit"):
        g.vis._run_ocr.assert_not_called()
    if fault == "no_ack":
        assert g.receipt.refresh_retry_sent and g.pf.state.money == 5
