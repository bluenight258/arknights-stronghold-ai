"""Exercise the two console switches without starting any game task."""

import shutil

from .harness import MAA_ROOT


def test_badge_farm_enables_auto_pick_and_repeat_but_respects_lock(
    tmp_path, live_server_factory, qt_browser, monkeypatch,
):
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    monkeypatch.setattr(ctrl, "probe_packet_capture", lambda **_: {"ok": False})
    monkeypatch.setattr(ctrl, "start_task", lambda *_: (False, "offline"))

    ui = qt_browser
    assert ui.open(server["base_url"] + "/")
    ui.wait_for("typeof metadataReady !== 'undefined' && metadataReady && !document.body.classList.contains('booting')")
    ui.eval_js("""(() => {
        selectedDevice = () => ({device:'win32'});
        validateAlphaArkStart = () => '';
        submitTask = async (op, cfg) => { window.testSubmitted = cfg; };
        selectMode('dry');
        updateManualSetting({auto_pick_strategy:false});
    })()""")
    ui.wait_for("!byId('chkAutoPickStrategy').checked")
    assert ui.eval_js("byId('chkFarmBadges').disabled && !byId('chkFarmBadges').checked")
    assert ui.click('[data-mode="auto"]')
    assert ui.eval_js("!byId('chkFarmBadges').disabled")
    ui.eval_js("byId('chkAutoNext').checked = false")
    assert ui.click("#chkFarmBadges")
    ui.wait_for("byId('chkAutoPickStrategy').checked && byId('chkAutoNext').checked")
    assert ui.eval_js("byId('chkFarmBadges').checked && byId('repeatHint').textContent.includes('彩标')")
    assert ui.eval_js("Array.from(document.querySelectorAll('.repeat-row')).every(el => el.scrollWidth <= el.clientWidth)")
    ui.eval_js("startTask()")
    ui.wait_for("window.testSubmitted?.farm_badges && window.testSubmitted.auto_next")
    assert ui.click('[data-mode="dry"]')
    ui.eval_js("startTask()")
    ui.wait_for("window.testSubmitted?.mode === 'dry' && !window.testSubmitted.farm_badges")
    ui.eval_js("""(() => {
        selectMode('auto');
        byId('selStrategy').add(new Option('测试策略','band_amiya'));
        byId('selStrategy').value = 'band_amiya';
        onStrategyChange();
        byId('chkLockStrategy').checked = true;
        onLockStrategyChange();
    })()""")
    assert ui.eval_js("byId('chkFarmBadges').disabled && !byId('chkFarmBadges').checked")
    assert ui.click("#chkLockStrategy")
    assert ui.eval_js("!byId('chkFarmBadges').disabled && !byId('chkFarmBadges').checked")
    assert not ui.console_errors
