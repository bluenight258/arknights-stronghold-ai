"""Synthetic shop label and face conflicts. No models or frame files required."""
from dataclasses import replace
from unittest.mock import Mock

import cv2
import pytest

from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, StrongholdVision
from test_packet_closure_skin import closure


@pytest.mark.parametrize("width", [960, 1280])
@pytest.mark.parametrize("case", [
    "exact", "threshold", "weak", "not_exact", "above", "below", "left", "right",
    "operator", "equipment_hit", "other_theme", "absent",
])
def test_only_an_exact_equipment_label_beats_a_higher_operator_hit(width, case):
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    vis = StrongholdVision(geo, data)
    h, k = width * 9 // 16, .9
    theme = "ursus" if case == "other_theme" else "closure"
    img = cv2.resize(closure(geo, k, height=540), (width, h))
    rect = geo.shop_card_rect(1, width, h, k, theme=theme)
    label = OcrBox("卫戍推荐信", rect.x + 10, round(rect.y + .80 * rect.h) - 6, 60, 12, .940999)
    changes = {
        "threshold": dict(score=.90), "weak": dict(score=.89),
        "not_exact": dict(text="卫戍 推荐信"), "above": dict(y=rect.y + rect.h // 2),
        "below": dict(y=rect.y + rect.h - 12), "left": dict(x=rect.x - 1),
        "right": dict(x=rect.x + rect.w - label.w + 1), "operator": dict(text="伊桑"),
    }
    label = replace(label, **changes.get(case, {}))
    hit = dict(name="圣聆初雪", kind="operator", confidence=.9531)
    if case == "equipment_hit":
        hit.update(name="多功能补剂", kind="equipment")
    vis._vision_ai = Mock(shop_faces_ready=True, digits_ocr_ready=False)
    vis._vision_ai.recognize_shop_slots.return_value = True, {1: hit}
    vis.detect_shop_theme = Mock(return_value=theme)
    vis.is_shop_expanded = Mock(return_value=True)
    vis.read_money = Mock(return_value=4)
    vis._visible_shop_rects = Mock(return_value={1: rect})

    def read(context, image, roi):
        if roi == geo.roi_top_banner(width, h):
            return [OcrBox("回合 5", roi.x + 4, roi.y + 1, 50, 14)]
        if roi == geo.roi_ready_button(width, h):
            return [OcrBox("准备就绪", roi.x + 4, roi.y + 1, 50, 14)]
        if roi == geo.roi_shop_strip(width, h) and case != "absent":
            return [label]
        return []

    vis._run_ocr = read
    st = vis.read_state(object(), img, k=k, read_shop=True, read_covenants=False, read_hp=False)
    vis._vision_ai.recognize_shop_slots.assert_called_once()
    card = st.shop_cards[1]
    if case in ("exact", "threshold"):
        assert (card.kind, card.name, card.confidence) == ("equipment", "卫戍推荐信", label.score)
    else:
        assert (card.kind, card.name, card.confidence) == (hit["kind"], hit["name"], hit["confidence"])
