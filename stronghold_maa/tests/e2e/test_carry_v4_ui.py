"""Select both independent V4 models without initiating a live task."""
import pytest

from .harness import MAA_ROOT


@pytest.mark.parametrize("suffix,title,band", [
    ("amiya", "阿米娅特化 S62 IT64", "band_amiya"),
    ("bonus", "复奏特化 S54 IT24", "band_bonus"),
])
def test_v4_workbench(live_server, qt_browser, suffix, title, band):
    key = "alphaark_carry_v4_" + suffix
    if not (MAA_ROOT / "models" / key / "manifest.json").is_file():
        pytest.skip("需要 V4 特化模型")
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    for zone in ("solo", "coop"):
        page.eval_js(f"setBrainZone('{zone}', '{key}')")
        page.wait_for(f"byId('selModel').value === '{key}'")
        assert page.eval_js("selectedBrainConfig().model_path") == key
        assert page.eval_js("selectedBrainConfig().play_mode") == zone
        assert title in page.eval_js("byId('alphaArkInlineTitle').textContent")
        if zone == "solo":
            assert title.split("特化")[0] in page.eval_js("byId('modelInfo').textContent.split('开局选策：').pop()")
        assert "就绪" in page.eval_js("byId('alphaArkInlineState').textContent")
        assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())") == ""
    assert page.eval_js("selectedBrainConfig().strategy_fallbacks[0]") == band
    for sid in ("band_amiya", "band_bonus"):
        assert page.set_value("#selStrategy", sid)
        assert page.eval_js("selectedBrainConfig().model_path") == key
    assert page.eval_js(f"alphaArkMeta.{key}_available = false") is False
    page.eval_js("renderAlphaArkInlineCard()")
    assert "不可用" in page.eval_js("byId('alphaArkInlineState').textContent")
    assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())")
    assert not page.console_errors
