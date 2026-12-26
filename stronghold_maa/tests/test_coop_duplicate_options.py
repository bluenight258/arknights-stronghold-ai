"""A six-option panel can contain several copies of the very same item."""
from dataclasses import replace

import pytest

from agent.vision import OcrBox
from test_coop_bounty_ocr import probe


COIN = "装备时销毁，并获得1资金"
FREE = "你接下来的2次刷新变为免费（可叠加），若存在其他队友则他们也获得"


def options(a, b, kind):
    desc, title = (COIN, "盟约之币") if kind == "item" else (FREE, "补给")
    return [
        dict(opt_idx=i, kind=kind, name=title if i in (a, b) else f"其他物品{i}",
             desc=desc if i in (a, b) else f"战斗结束后获得{i + 1}次刷新", coin=0)
        for i in range(6)
    ]


def panel(cards, *, missing=None, selected=None, slide=0):
    boxes = []
    for i, card in enumerate(cards):
        x = 184 + (i % 3) * 342 + slide
        y = 139 + (i // 3) * 296 - 20 * (i == selected)
        if i != missing:
            boxes.append(OcrBox(card["name"], x + 100, y, 89, 23))
        desc = card["desc"]
        boxes.append(OcrBox(desc[:16], x, y+72, 232, 18))
        if len(desc) > 16:
            boxes.append(OcrBox(desc[16:], x+2, y+95, 220, 18))
        if i == selected:
            boxes.append(OcrBox("确认选择", x+90, y+203, 106, 26))
    return boxes


@pytest.mark.parametrize("a,b", [(0, 1), (1, 2), (0, 3), (4, 1), (5, 0)])
@pytest.mark.parametrize("kind", ["item", "tactic"])
@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("slide", [-50, 45])
def test_identical_copy_must_belong_to_the_ranked_card(a, b, kind, width, slide):
    cards = options(a, b, kind)
    loc = probe(panel(cards, slide=slide)[::-1], [cards[b], cards[a]], width=width)
    assert [z["opt_idx"] for z in loc["all_matches"]] == [b, a]
    for hit in loc["all_matches"]:
        n = hit["opt_idx"]
        x, y = hit["tap_point"]
        assert abs(x*1280/width - (312 + (n % 3)*342 + slide)) < 90
        assert abs(y*1280/width - (196 + (n // 3)*296)) < 75


@pytest.mark.parametrize("width", [960, 1280, 1920])
def test_missing_title_uses_the_correct_duplicate_body_not_the_other_copy(width):
    cards = options(1, 4, "tactic")
    boxes = panel(cards, missing=4)
    loc = probe(boxes, [cards[4]], width=width)
    assert loc["matched"]["match_mode"] == "desc_slot"
    assert loc["matched"]["tap_point"][1] > .34 * width
    # If even the full description is unavailable, no tap is synthesized from the index.
    boxes = [replace(b, text="队伍文字遮挡") if b.x == 526 and b.y > 475 else b for b in boxes]
    assert probe(boxes, [cards[4]], width=width)["matched"] is None


@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("chosen", range(6))
def test_inline_button_on_another_card_does_not_confirm_the_click(width, chosen):
    cards = options(0, 4, "item")
    boxes = panel(cards, selected=chosen)
    correct = probe(boxes, [cards[chosen]], width=width)
    if chosen >= 3:
        assert correct["confirm_point"] is not None
    for other in range(6):
        if chosen == other:
            continue
        loc = probe(boxes, [cards[other]], width=width)
        assert loc["matched"] is not None
        assert loc["confirm_point"] is None


@pytest.mark.parametrize("shape", ["one_row", "one_column", "two_columns", "clipped"])
def test_sparse_frames_are_not_assigned_a_grid(shape):
    from agent.vision import StrongholdVision
    boxes = panel(options(0, 1, "item"))
    if shape == "one_row":
        boxes = [b for b in boxes if b.y < 300]
    if shape == "one_column":
        boxes = [b for b in boxes if b.x < 410]
    if shape == "two_columns":
        boxes = [b for b in boxes if b.x < 810]
    if shape == "clipped":
        boxes = [b for b in boxes if b.y > 300 or b.x < 400]
    assert StrongholdVision._coop_reward_cells([(i, b, b.text) for i, b in enumerate(boxes)], 1280, 720) == {}
