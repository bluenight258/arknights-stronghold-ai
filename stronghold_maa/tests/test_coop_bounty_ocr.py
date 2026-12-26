"""Regression for a six-choice bounty with two different enemies at the same price."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.vision import OcrBox, StrongholdVision


HUNTER = "赏金猎人“骑士”"
NINJA = "水遁忍者"
TITLE = "悬赏·特异II"
LEAD = "为自身接下来两场作战添加1只"
PAY = "，将其击倒者获得2资金"


def target(i, enemy):
    return dict(name=TITLE, desc=LEAD + enemy + PAY, kind="bounty", coin=2, opt_idx=i)


def probe(boxes, targets, *, width=1280, coop=True):
    v = object.__new__(StrongholdVision)
    k = width / 1280
    scaled = [OcrBox(b.text, *(round(z*k) for z in (b.x, b.y, b.w, b.h)), b.score) for b in boxes]
    v._run_ocr = Mock(return_value=scaled)
    image = np.zeros((int(720*k), width, 3), np.uint8)
    loc = v.locate_decision_card_by_meta(None, image, targets, coop_mode=coop)
    v._run_ocr.assert_called_once()
    return loc


def hunter_boxes():
    return [
        OcrBox(TITLE, 285, 138, 106, 24, .93),
        OcrBox(LEAD + "水遁", 184, 209, 250, 20),
        OcrBox("忍者" + PAY, 184, 232, 202, 20),
        OcrBox("悬赏·特异", 627, 435, 116, 24),
        OcrBox(LEAD + "炫目", 526, 507, 250, 20),
        OcrBox("刀技厨师，将其击倒者获得3资金", 526, 530, 234, 20),
        OcrBox("悬赏·特异ⅡI", 961, 436, 124, 24, .91),
        OcrBox(LEAD + "赏金", 867, 507, 252, 20),
        OcrBox("猎人“骑士”" + PAY[:-1], 866, 529, 254, 20),
        OcrBox("金", 868, 553, 18, 20),
    ]


@pytest.mark.parametrize("width", [960, 1066, 1280, 1600, 1920])
@pytest.mark.parametrize("order", ["first", "last", "alone"])
@pytest.mark.parametrize("reversed_boxes", [True, False])
def test_same_title_same_money_different_enemy(width, order, reversed_boxes):
    hunter, ninja = target(5, HUNTER), target(0, NINJA)
    targets = dict(first=[hunter, ninja], last=[ninja, hunter], alone=[hunter])[order]
    boxes = hunter_boxes()
    loc = probe(boxes[::-1] if reversed_boxes else boxes, targets, width=width)
    assert loc["matched"]["opt_idx"] == targets[0]["opt_idx"]
    by_id = {m["opt_idx"]: m for m in loc["all_matches"]}
    assert set(by_id) == {c["opt_idx"] for c in targets}
    x, y = by_id[5]["tap_point"]
    assert .72 < x/width < .82 and .37 < y/width < .45
    assert by_id[5]["match_mode"] == "desc_three_lines"
    if order != "alone":
        x, y = by_id[0]["tap_point"]
        assert .18 < x/width < .29 and .11 < y/width < .2


@pytest.mark.parametrize("issue", [
    "missing", "other_column", "other_row", "wrong_price", "different_enemy",
    "wrong_duration", "weak", "duplicate", "wrong_last_character",
])
def test_incomplete_reward_cannot_be_assigned_to_another_enemy(issue):
    boxes = hunter_boxes()
    if issue == "missing":
        boxes.pop()
    elif issue == "other_column":
        boxes[-1] = replace(boxes[-1], x=527)
    elif issue == "other_row":
        boxes[-1] = replace(boxes[-1], y=624)
    elif issue == "wrong_price":
        boxes[-2] = replace(boxes[-2], text=boxes[-2].text.replace("2资", "3资"))
    elif issue == "different_enemy":
        boxes[-2] = replace(boxes[-2], text=boxes[-2].text.replace("骑士", "弓手"))
    elif issue == "wrong_duration":
        boxes[-3] = replace(boxes[-3], text=boxes[-3].text.replace("接下来两场", "下场"))
    elif issue == "weak":
        boxes[-2] = replace(boxes[-2], score=.42)
    elif issue == "duplicate":
        boxes += [OcrBox(b.text, b.x-340, b.y-296, b.w, b.h) for b in boxes[-3:]]
    else:
        boxes[-1] = replace(boxes[-1], text="币")
    hunter, ninja = target(5, HUNTER), target(0, NINJA)
    assert probe(boxes, [hunter])["matched"] is None
    assert probe(boxes, [hunter, ninja])["matched"]["opt_idx"] == 0


@pytest.mark.parametrize("lines", [1, 2, 3])
def test_boss_name_with_only_one_letter_needs_the_complete_body(lines):
    desc = "为自身下场作战添加1个W，将其击倒者获得1资金"
    parts = {1: [desc], 2: [desc[:16], desc[16:]], 3: [desc[:16], desc[16:-1], "金"]}[lines]
    panel = [OcrBox("悬赏", 282, 153, 48, 19), OcrBox("为自身下场作战添加1个邪魔的利刃", 184, 211, 247, 20)]
    panel += [OcrBox(word, 526, 506 + 23*i, 248 if len(word) > 1 else 18, 19) for i, word in enumerate(parts)]
    card = dict(opt_idx=4, kind="bounty", name="W·悬赏", desc=desc, coin=1)
    match = probe(panel, [card])["matched"]
    assert 500 < match["tap_point"][0] < 800 and match["tap_point"][1] > 480


def test_three_line_bounty_recovery_is_coop_only():
    assert probe(hunter_boxes()[-4:], [target(5, HUNTER)], coop=False)["matched"] is None
