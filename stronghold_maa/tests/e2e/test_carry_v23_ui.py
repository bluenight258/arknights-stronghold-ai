"""Switch both workbench modes using the real V2.3 menu and offline controls."""

import pytest

from .harness import MAA_ROOT


@pytest.mark.skipif(
    not (MAA_ROOT / "models/alphaark_carry_v23/manifest.json").is_file(),
    reason="需要 V2.3 IT64 模型",
)
def test_workbench_native_carry_it64(live_server, qt_browser):
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    for zone in ("solo", "coop"):
        page.eval_js(f"setBrainZone('{zone}', 'alphaark_carry_v23')")
        page.wait_for("byId('selModel').value === 'alphaark_carry_v23'")
        assert page.eval_js("selectedBrainConfig().model_path") == "alphaark_carry_v23"
        assert page.eval_js("selectedBrainConfig().play_mode") == zone
        assert "V2.3 IT64" in page.eval_js("byId('alphaArkInlineTitle').textContent")
        assert "就绪" in page.eval_js("byId('alphaArkInlineState').textContent")
        assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())") == ""
    assert page.eval_js("selectedBrainConfig().strategy_fallbacks.slice(0, 4)") == [
        "band_bonus", "band_amiya", "band_fund", "band_takecare",
    ]
    for sid in ("band_bonus", "band_amiya", "band_fund", "band_takecare"):
        assert page.set_value("#selStrategy", sid)
        assert page.eval_js("byId('selStrategy').value") == sid
        assert page.eval_js("selectedBrainConfig().model_path") == "alphaark_carry_v23"
    assert page.eval_js("alphaArkMeta.alphaark_carry_v23_available = false") is False
    page.eval_js("renderAlphaArkInlineCard()")
    assert "不可用" in page.eval_js("byId('alphaArkInlineState').textContent")
    assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())")
    assert not page.console_errors
