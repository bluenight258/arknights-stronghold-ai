"""实机 R7 / R10 寻呼模块，卡池不足三人时也走免费招募。"""
import cv2
import numpy as np
import pytest

from agent import classic_shop
from agent.geometry import PixelRect
from agent.packet_fast import PacketEvent, PacketMatchState


def _send(s, msg, cards, bag, *, kind="round_sync", **extra):
    p = dict(source_msg=msg, round_num=7, is_rest_phase=True, is_battle=False,
             shop_cards=cards, equip_bag=bag, in_promo_pick=False)
    p.update(extra)
    s.apply_event(PacketEvent(seq=s.last_seq + 1, ts=1., kind=kind, payload=p))


PAGER = dict(slot=4, name="寻呼模块", occupied=True)
CARDS = [dict(slot=i, name=n, price=0, kind="operator") for i, n in ((4, "卡达"), (5, "艾雅法拉"))]


@pytest.mark.parametrize("count", (1, 2))
def test_pager_short_supply_retransmit_then_restore(count):
    s = PacketMatchState()
    _send(s, 302, [dict(CARDS[0], price=2)], [PAGER])
    _send(s, 306, CARDS[-count:], [])
    assert s.in_promo_pick and set(s.shop_cards) == set(range(6 - count, 6))
    _send(s, 306, CARDS[-count:], [])
    assert s.in_promo_pick
    _send(s, 306, [dict(CARDS[0], price=2)], [])
    assert not s.in_promo_pick


@pytest.mark.parametrize("opts", [
    dict(bag=[PAGER]), dict(msg=302), dict(round_num=8), dict(incremental=True),
    dict(cards=[CARDS[0]]), dict(cards=[dict(CARDS[1], price=1)]),
    dict(cards=[dict(CARDS[1], kind="equipment")]),
    dict(cards=[dict(CARDS[1], locked=True)]), dict(cards=[dict(CARDS[1], uncertain=True)]),
    dict(is_ready=True), dict(is_battle=True),
])
def test_pager_does_not_convert_normal_sales(opts):
    s = PacketMatchState()
    _send(s, 302, [], [PAGER])
    _send(s, **dict(dict(msg=306, cards=CARDS, bag=[]), **opts))
    assert not s.in_promo_pick


@pytest.mark.parametrize("n", (1, 2))
def test_pager_needs_disabled_buttons_and_empty_slots(n):
    pitch = classic_shop.TAG_PITCH
    tags = np.zeros((66, 7 * pitch, 3), np.uint8)
    for i in range(7-n, 7):
        cv2.ellipse(tags, (i*pitch + pitch//2, 33), (15, 17), 0, 0, 360, (191, 247, 35), 3)
    image = np.zeros((300, 696, 3), np.uint8)
    cards = [PixelRect(i * 116, 156, 116, 144) for i in range(6)]
    ctrl = PixelRect(0, 0, 316, 156)
    for c in cards[:6-n]:
        for x in range(34, 82, 6):
            image[223:231, c.x+x:c.x+x+2] = 74
    def count():
        return classic_shop.short_free_pick(image, cards, ctrl, tags)
    assert not classic_shop.free_pick(tags)
    for val in (235, 120):
        image[78:106, :, :] = val
        for x in (20, 178):
            image[78:106, x:x+24] = 24
        assert count() == (n if val == 120 else 0)
    image[220:235, cards[5-n].x:cards[5-n].x+116] = 0
    assert count() == 0
