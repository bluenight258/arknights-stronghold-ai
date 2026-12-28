"""离屏交互回归，使用独立预设与假任务，禁止实际连接设备。"""
import json
import os
import shutil
import threading
import time

import pytest

from .harness import MAA_ROOT


@pytest.fixture
def workbench(tmp_path, live_server_factory, qt_browser, monkeypatch):
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    controller = server["controller"]
    monkeypatch.setattr(controller, "discover_devices", lambda: {"adb": [], "win32": []})
    assert qt_browser.open(server["base_url"] + "/")
    qt_browser.wait_for("connected && metadataReady && !byId('btnStart').disabled")
    yield qt_browser, controller
    assert not qt_browser.console_errors


def test_model_endpoints_are_local_and_never_accept_paths(tmp_path, live_server_factory):
    service = live_server_factory(tmp_path)
    client = service["client"]
    path = "/api/model-library"
    external = {"Origin": "https://example.invalid"}
    assert client.get(path, headers=external).status_code == 403
    assert client.post(path, {"action": "sync"}, headers=external).status_code == 403
    assert client.post_raw(path, b"{}", content_type="text/plain").status_code == 403
    assert client.post_raw(path, b"{").status_code == 400
    assert client.post(path, {"action": "install", "id": "alphaark", "url": "x"}).status_code == 409
    assert client.post(path, {"action": "import-onnx", "path": "x"}).status_code == 409
    assert client.post(path, {"action": "check", "automatic": "false"}).status_code == 409
    assert client.post(path, {"action": "check", "automatic": True, "url": "x"}).status_code == 409
    assert client.post(path, {"action": "check", "automatic": False}, headers=external).status_code == 403
    assert client.post(path, {"action": "seen", "source": "community", "token": "old"}).status_code == 409
    assert not (tmp_path / "model_library").exists()


def test_model_library_offline_refresh_filter_and_error(workbench, monkeypatch):
    page, ctrl = workbench
    from agent.model_catalog import ModelError

    items = []

    def sync(*, automatic):
        if automatic:
            return False
        items.extend([
            dict(id="example", adapter="onnx", name="ONNX 试验", version="1",
                 description="<img src=x onerror=alert(1)>", installed=None,
                 present=False, published=True, versions=[], download_bytes=1024),
            dict(id="alphaark", adapter="alphaark", name="原版", version="2",
                 description="测试", installed="1", present=True, published=True,
                 versions=["1"], download_bytes=4096),
        ])
        return True

    def fail(key, report, *, expected_version):
        assert key == "example" and expected_version == "1"
        raise ModelError("文件校验失败")

    monkeypatch.setattr(ctrl.library, "list", lambda: {"models": items})
    monkeypatch.setattr(ctrl.model_feeds, "request", sync)
    monkeypatch.setattr(ctrl.library, "install", fail)
    assert page.click(".library-open")
    page.wait_for("byId('libraryNotice').textContent.includes('检查更新')")
    assert items == []
    assert page.click("#librarySync")
    page.wait_for("byId('libraryRows').children.length === 2")
    assert not page.eval_js("!!byId('libraryRows').querySelector('img')")
    assert page.click("#libraryFilters [data-filter='updates']")
    assert page.eval_js("byId('libraryRows').children.length === 1")
    assert page.click("#libraryFilters [data-filter='all']")
    page.eval_js("byId('librarySearch').value='onnx', byId('librarySearch').dispatchEvent(new Event('input'))")
    assert page.eval_js("byId('libraryRows').children.length === 1")
    assert page.click("#libraryRows [data-model-id='example'] button")
    page.wait_for("byId('libraryNotice').textContent === '文件校验失败'")
    assert page.eval_js("!byId('librarySync').disabled")
    assert not ctrl._proc


def test_model_library_background_updates_before_open(tmp_path, live_server_factory, qt_browser, monkeypatch):
    from model_feed_fixture import community, install_demo, official

    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl, page = server["controller"], qt_browser
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    install_demo(ctrl.library)
    feeds, calls = ctrl.model_feeds, []
    responses = {"official": official(2, "2", add=True), "community": community()}

    def fetch(source):
        calls.append(source)
        return responses[source]

    monkeypatch.setattr(feeds, "_fetch", fetch)
    feeds.automatic = True
    assert page.open(server["base_url"] + "/")
    page.wait_for("connected && metadataReady && !byId('librarySync').disabled && "
                  "document.querySelector('.library-open.library-unread') !== null")
    assert not page.eval_js("byId('utilityDock').open")
    assert sorted(calls) == ["community", "official"]
    assert page.eval_js("document.querySelector('.library-open').title.includes('1 个模型可更新')")
    assert page.click(".library-open")
    page.wait_for("byId('utilityDock').open && byId('libraryRows').textContent.includes('新上架')")
    assert page.click("#librarySeen")
    page.wait_for("byId('librarySeen').hidden && !byId('libraryRows').textContent.includes('新上架')")
    assert page.click("#libraryFilters [data-filter='updates']")
    page.wait_for("byId('libraryRows').children.length === 1 && byId('libraryRows').textContent.includes('1 → 2')")
    assert page.click("#libraryFilters [data-filter='community']")
    page.wait_for("byId('libraryRows').textContent.includes('新收录')")
    assert page.eval_js("byId('libraryRows').textContent.includes('<img src=x>') && "
                        "!byId('libraryRows').querySelector('img, script, a') && "
                        "!byId('libraryRows').textContent.includes('安装')")
    assert page.click("#librarySeen")
    page.wait_for("byId('librarySeen').hidden && !byId('libraryRows').textContent.includes('新收录')")
    assert len(calls) == 2
    assert page.eval_js("document.querySelector('.library-open').title === '1 个模型可更新'")
    responses["community"] = community("b" * 64, day="13")
    responses["official"] = b"bad"
    assert page.click("#librarySync")
    page.wait_for("!byId('librarySync').disabled && byId('libraryCloud').classList.contains('failed') && "
                  "byId('libraryRows').textContent.includes('有变化')")
    assert len(calls) == 4
    assert page.click("#libraryFilters [data-filter='updates']")
    assert page.eval_js("byId('libraryRows').textContent.includes('1 → 2')")
    assert not ctrl._proc and not ctrl._model_job["busy"] and not page.console_errors
    assert (ctrl.library.models / "demo.onnx").read_bytes() == b"demo1"


def test_visible_workbench_retries_then_checks_again_without_clicks(tmp_path, live_server_factory,
                                                                  qt_browser, monkeypatch):
    from agent import model_feeds
    from model_feed_fixture import community, official

    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl, page = server["controller"], qt_browser
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    monkeypatch.setattr(model_feeds, "RETRY", 0.5)
    monkeypatch.setattr(model_feeds, "INTERVAL", 1)
    ctrl.model_feeds.automatic = True
    calls = {"official": 0, "community": 0}

    def fetch(source):
        calls[source] += 1
        if source == "community":
            if calls[source] == 1:
                raise OSError("offline")
            return community()
        count = min(3, calls[source])
        return official(count, str(count))

    monkeypatch.setattr(ctrl.model_feeds, "_fetch", fetch)
    assert page.open(server["base_url"] + "/")
    page.wait_for("byId('libraryCloudStatus').textContent.includes('正式目录 R3') && "
                  "byId('libraryCloudStatus').textContent.includes('社区 1 条新动态') && "
                  "!byId('librarySync').disabled", timeout_sec=14)
    assert min(calls.values()) >= 3
    assert not page.eval_js("byId('utilityDock').open")
    assert not ctrl._proc and not ctrl.model_feeds.snapshot()["errors"] and not page.console_errors


def test_ready_review_threshold_survives_reload(workbench):
    page, controller = workbench
    assert page.click("#openSettings")
    page.wait_for("byId('settingsDialog').open && byId('selReadyReviewPct').value === '60'")
    assert controller.get_manual_control()["ready_review_pct"] == 60
    for pct in (0, 40, 50, 60):
        assert page.click("[data-for=selReadyReviewPct] .cselect-trigger")
        assert page.click(f"[data-for=selReadyReviewPct] [data-value='{pct}']")
        deadline = time.monotonic() + 5
        while controller.get_manual_control()["ready_review_pct"] != pct and time.monotonic() < deadline:
            page.pump_events(50)
        assert controller.get_manual_control()["ready_review_pct"] == pct
        assert page.open(page.eval_js("location.href"))
        page.wait_for(f"connected && metadataReady && byId('selReadyReviewPct').value === '{pct}'")
        assert page.click("#openSettings")
        page.wait_for("byId('settingsDialog').open")


def test_alphaark_battle_sim_setting_survives_reload(workbench):
    page, controller = workbench
    assert page.click("#openSettings")
    page.wait_for("byId('settingsDialog').open && byId('chkBattleSimRerank').checked")
    assert page.eval_js("byId('selBattleSimLevel').value") == "auto"
    assert page.click("[data-for=selBattleSimLevel] .cselect-trigger")
    assert page.click("[data-for=selBattleSimLevel] [data-value=deep]")
    deadline = time.monotonic() + 5
    while controller.get_manual_control()["battle_sim_level"] != "deep" and time.monotonic() < deadline:
        page.pump_events(50)
    assert controller.get_manual_control()["battle_sim_level"] == "deep"
    assert page.click("#chkBattleSimRerank")
    page.wait_for("!byId('chkBattleSimRerank').checked")
    # Wait for the POST to reach the controller, not only the browser's native checkbox update.
    deadline = time.monotonic() + 5
    while controller.get_manual_control()["battle_sim_rerank"] and time.monotonic() < deadline:
        page.pump_events(50)
    assert not controller.get_manual_control()["battle_sim_rerank"]
    assert page.open(page.eval_js("location.href"))
    page.wait_for("connected && metadataReady && !byId('chkBattleSimRerank').checked")
    page.wait_for("byId('selBattleSimLevel').value === 'deep' && byId('selBattleSimLevel')._cselect.trigger.disabled")
    assert page.click("#openSettings")
    page.wait_for("byId('settingsDialog').open")
    assert page.click("#chkBattleSimRerank")
    deadline = time.monotonic() + 5
    while not controller.get_manual_control()["battle_sim_rerank"] and time.monotonic() < deadline:
        page.pump_events(50)
    assert controller.get_manual_control()["battle_sim_rerank"]
    page.wait_for("!byId('selBattleSimLevel')._cselect.trigger.disabled && byId('selBattleSimLevel').value === 'deep'")


def test_license_and_source_in_settings(workbench):
    page, _ = workbench
    assert not page.eval_js("byId('settingsDialog').open")
    assert page.click("#openSettings")
    page.wait_for("byId('settingsDialog').open")
    assert page.eval_js("""(() => {
        const entry = [...document.querySelectorAll('#settingsDialog summary')]
            .find(el => el.textContent.includes('许可与源码'))
        if (!entry) return false
        entry.click()
        const text = entry.closest('details').innerText
        return ['AGPLv3', '免费', 'NOTICE.md', 'stronghold_maa/frontend', 'CC BY-NC 4.0']
            .every(item => text.includes(item))
    })()""")
    for width in (1366, 390):
        page.view.resize(width, 844)
        page.wait_for(f"innerWidth === {width}")
        assert page.eval_js("byId('settingsDialog').scrollWidth <= byId('settingsDialog').clientWidth + 1")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert not page.eval_js("byId('settingsDialog').open")


def test_layout_mode_switch_and_keyboard(workbench):
    page, _ = workbench
    assert page.eval_js("new Set([...document.querySelectorAll('[id]')].map(x=>x.id)).size === document.querySelectorAll('[id]').length")
    for w, h in ((1380, 900), (1024, 720), (390, 844)):
        page.view.resize(w, h)
        page.pump_events(100)
        assert page.eval_js("document.documentElement.scrollWidth <= innerWidth")
        assert page.eval_js("byId('btnStart').getBoundingClientRect().bottom <= innerHeight")
    page.view.resize(1380, 900)
    page.wait_for("innerWidth === 1380 && byId('launchSettings').offsetHeight > 0")
    assert page.click("[data-for=selStrategy] .cselect-trigger")
    page.wait_for("""(() => {
        const box = byId("launchSettings").getBoundingClientRect()
        const { trigger, menu } = byId("selStrategy")._cselect
        const rect = menu.getBoundingClientRect()
        return rect.left >= box.left && rect.right <= box.right && menu.offsetWidth > trigger.offsetWidth
    })()""")
    assert page.click("[data-for=selStrategy] .cselect-trigger")
    page.click("[data-for=selBrain] .cselect-trigger")
    page.eval_js("document.querySelector('[data-for=selBrain] .cselect-trigger').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowDown',bubbles:true}))")
    page.eval_js("document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))")
    assert page.eval_js("byId('selBrain').value") == "astra"
    page.set_value("#selRuleFocus", "炎")
    page.click("#btnZoneCoop")
    page.click("#btnZoneSolo")
    assert page.eval_js("[byId('selBrain').value,byId('selRuleFocus').value]") == ["astra", "炎"]


@pytest.mark.parametrize("engine,label", [("astra", "gpt6.3Astra规则脚本"), ("nana", "奈奈纯规则脚本")])
def test_rule_engine_selection_recalculation_and_start_without_models(workbench, monkeypatch, engine, label):
    page, ctrl = workbench
    payloads = []

    def capture(payload):
        payloads.append(payload)
        return False, "离线测试，不启动任务"

    monkeypatch.setattr(ctrl, "start_task", capture)
    assert page.eval_js("byId('selBrain').value") == "onnx"
    assert page.click("[data-for=selBrain] .cselect-trigger")
    assert page.click(f"[data-for=selBrain] [data-value={engine}]")
    assert page.eval_js("byId('selBrain').value") == engine
    assert page.eval_js("document.querySelector('[data-for=selBrain] .cselect-trigger').title") == label
    assert page.eval_js("!byId('fieldModel').offsetHeight && byId('fieldRuleFocus').offsetHeight > 0")
    assert label in page.eval_js("byId('modelInfo').textContent")
    assert page.set_value("#selRuleFocus", "炎")
    assert page.click("#btnZoneCoop")
    assert page.eval_js("byId('selBrain').value === 'onnx' && !byId('fieldRuleFocus').offsetHeight")
    assert page.click("#btnZoneSolo")
    assert page.eval_js("selectedBrainConfig()") == {
        "brain": engine,
        "play_mode": "solo",
        "zone": "solo",
        "coop": False,
        "model_path": f"{engine}:炎",
        "focus_faction": "炎",
    }

    assert page.click("#dtabEditor")
    assert page.set_value("#edRound", "5")
    assert page.set_value("#edMoney", "12")
    assert page.click("#btnApplyAiMemory")
    page.wait_for(f"byId('memPredictResult').textContent.includes('{label}')")
    active = ctrl._get_or_create_shadow_controller()._active_brain
    assert (active.brain_mode, active.focus_faction) == (engine, "炎")
    assert page.click("#tabMain")

    assert page.click("[data-mode=dry]")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert len(payloads) == 1
    assert (
        payloads[0]["mode"],
        payloads[0]["play_mode"],
        payloads[0]["brain"],
        payloads[0]["model_path"],
        payloads[0]["focus_faction"],
    ) == (
        "dry", "solo", engine, f"{engine}:炎", "炎",
    )
    assert page.set_value("#selRuleFocus", "")
    assert page.eval_js("selectedBrainConfig().model_path") == f"{engine}:auto"
    assert page.set_value("#selBrain", "onnx")
    assert page.eval_js("byId('fieldModel').offsetHeight > 0 && !byId('fieldRuleFocus').offsetHeight")
    assert page.eval_js("selectedBrainConfig().brain === 'onnx' && !selectedBrainConfig().focus_faction")


def test_logs_are_primary_and_bounded_without_growing_page(workbench):
    page, ctrl = workbench
    size = """[byId('terminal').clientHeight, byId('terminal').scrollHeight,
               document.documentElement.scrollHeight, byId('btnStart').getBoundingClientRect().bottom]"""
    assert page.eval_js("!document.querySelector('#memBoardGrid,#tacticalTwin,#btnToggleMem,#btnViewTwin')")
    for width, height in ((1440, 960), (1100, 760), (390, 844), (320, 640)):
        page.view.resize(width, height)
        page.pump_events(100)
        first = page.eval_js(size)
        assert first[0] >= height * (0.5 if width > 800 else 0.26)
        assert first[3] <= height
        assert first[2] <= height, (width, height, first)
        assert page.eval_js("document.documentElement.scrollWidth <= innerWidth")
        if width == 1440:
            for i in range(850):
                ctrl.append_log("info", "长日志 " + str(i) + " · " + "连续托管" * 30)
            page.wait_for("byId('terminal').textContent.includes('长日志 849')")
        filled = page.eval_js(size)
        assert filled[1] > filled[0] and filled[0] == first[0] and filled[2] == first[2]
        assert page.eval_js("byId('terminal').children.length <= 800")
        assert page.eval_js("byId('terminal').scrollWidth <= byId('terminal').clientWidth")
        assert page.click("#btnDetails")
        assert page.click("#dtabModel")
        assert page.eval_js("byId('utilityDock').open && byId('dpaneModel').offsetHeight > 0")
        assert page.eval_js("Array.from(document.querySelectorAll('#utilityDock .sub-dock-tabs')).every(x => x.scrollWidth <= x.clientWidth + 1)")
        assert page.click("#utilityDock .icon-btn")
        assert page.eval_js(size)[0] == first[0]


def test_search_highlight_copy_filter_clear_and_restore(workbench):
    page, ctrl = workbench
    ctrl.append_log("info", "选择策略 [AlphaArk] P1")
    ctrl.append_log("warn", "复核 [alphaark] P2")
    ctrl.append_log("error", "异常 <img src=x onerror=alert(1)>")
    ctrl.append_log("ok", "[对局结算] 第 1 局 · 模拟完成")
    page.wait_for("byId('terminal').textContent.includes('[AlphaArk]')")
    assert not page.eval_js("!!byId('terminal').querySelector('img')")
    assert page.set_value("#logSearch", "[alphaark]")
    page.wait_for("byId('terminal').children.length === 2")
    assert page.eval_js("byId('terminal').querySelectorAll('mark').length") == 2
    assert page.click("[data-filter=warn]")
    page.wait_for("byId('terminal').children.length === 1")
    page.eval_js("""Object.defineProperty(navigator, 'clipboard', { configurable:true,
                    value:{ writeText: async text => { window.copiedLog = text; }} })""")
    assert page.click("#copyLogs")
    page.wait_for("window.copiedLog?.includes('[warn] 复核 [alphaark] P2')")
    assert "P1" not in page.eval_js("window.copiedLog")
    assert page.click("#tabPreset")
    assert page.click("#tabMain")
    assert page.eval_js("byId('logSearch').value === '[alphaark]' && byId('terminal').children.length === 1")
    assert page.click("[data-filter=error]")
    assert page.click(".log-empty button")
    assert page.click("[data-filter=decision]")
    assert "P1" in page.eval_js("byId('terminal').innerText")
    assert page.click("[data-filter=settlement]")
    assert page.eval_js("byId('terminal').children.length === 1 && byId('terminal').innerText.includes('模拟完成')")
    assert page.click("[data-filter=all]")
    assert page.click("#btnDockClearLogs")
    assert "已清屏" in page.eval_js("byId('terminal').innerText")
    assert any("P2" in x["text"] for x in ctrl.get_status()["logs"])
    ctrl.append_log("ok", "清屏后的消息")
    page.wait_for("byId('terminal').innerText.includes('清屏后的消息')")
    assert "P1" not in page.eval_js("byId('terminal').innerText")
    assert page.click("#restoreLogs")
    assert "P1" in page.eval_js("byId('terminal').innerText")


def test_scroll_pauses_follow_and_preserves_position_across_pages(workbench):
    page, ctrl = workbench
    for i in range(60):
        ctrl.append_log("info", "上一局策略 " + str(i))
    page.wait_for("byId('terminal').textContent.includes('上一局策略 59')")
    page.wait_for("byId('terminal').scrollTop > 50")
    page.eval_js("byId('terminal').scrollTop = 41")
    page.wait_for("byId('logFollow').getAttribute('aria-pressed') === 'false'")
    assert page.click("#dtabEditor")
    ctrl.append_log("info", "下一局")
    page.wait_for("byId('terminal').textContent.includes('下一局')")
    assert page.click("#tabMain")
    page.wait_for("byId('jumpToLatest')?.textContent.includes('1 条')")
    assert abs(page.eval_js("byId('terminal').scrollTop") - 41) <= 1
    assert page.click("#jumpToLatest")
    page.wait_for("byId('terminal').scrollTop > 50 && !byId('jumpToLatest')")
    assert page.eval_js("byId('logFollow').getAttribute('aria-pressed')") == "true"


def test_paused_logs_preserve_visible_row_while_old_entries_roll_off(workbench):
    page, ctrl = workbench
    for i in range(800):
        ctrl.append_log("info", f"消息 {i}")
        if i == 399:
            # The server trims back to 600 on overflow. Deliver more than one batch.
            page.wait_for("byId('terminal').textContent.includes('消息 399')")
    page.wait_for("byId('terminal').children.length === 800 && byId('terminal').scrollTop > 0")
    page.eval_js("""(() => {
        const el = byId('terminal')
        window.readingRow = el.children[50]
        el.scrollTop = window.readingRow.offsetTop - 18
    })()""")
    page.wait_for("!!byId('jumpToLatest')")
    pos = "window.readingRow.getBoundingClientRect().top"
    initial = page.eval_js(pos)
    for i in range(5):
        ctrl.append_log("info", f"新消息 {i}")
    page.wait_for("byId('jumpToLatest')?.textContent.includes('5 条')")
    assert abs(page.eval_js(pos) - initial) <= 1


def test_screenshot_is_fetched_only_while_viewing_and_old_frames_cannot_be_targeted(workbench):
    page, ctrl = workbench
    ctrl.debug_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MAA_ROOT / "ui" / "assets" / "exusiai_idle.png", ctrl.debug_img)
    requests = "performance.getEntriesByType('resource').filter(x => x.name.includes('/api/screenshot?')).length"
    page.wait_for("latestAvailableShotTs > 0")
    assert page.eval_js(requests) == 0
    assert page.click("#btnViewShot")
    page.wait_for("lastShotTs > 0 && byId('shotImg').naturalWidth > 0")
    assert page.eval_js(requests) == 1
    assert page.set_value("#chkShotAutoStream", False)
    assert page.click("#btnAimEquip")
    assert page.eval_js("aimEquipMode")
    ts = time.time() + 3
    os.utime(ctrl.debug_img, (ts, ts))
    page.wait_for("lastShotTs < latestAvailableShotTs && !aimEquipMode")
    assert page.click("#btnAimEquip")
    assert not page.eval_js("aimEquipMode")
    assert page.click("#utilityDock .icon-btn")
    old = page.eval_js("latestAvailableShotTs")
    os.utime(ctrl.debug_img, (ts + 3, ts + 3))
    page.wait_for(f"latestAvailableShotTs > {old}")
    assert page.eval_js(requests) == 1
    assert page.click("#btnViewShot")
    page.wait_for("lastShotTs === latestAvailableShotTs")
    assert page.eval_js(requests) == 2


def test_one_off_capture_preserves_repeat_and_manual_strategy(workbench, monkeypatch):
    page, ctrl = workbench
    assert page.click("[data-mode=auto]")
    assert page.set_value("#selStrategy", "band_amiya")
    assert page.set_value("#chkLockStrategy", True)
    assert page.set_value("#chkAutoNext", False)
    original_selection = page.eval_js("selectedBrainConfig()")
    original_status = ctrl.get_status
    received = []

    def status(*args, **kwargs):
        return dict(original_status(*args, **kwargs), status="running", config={
            "mode": "check", "auto_next": True, "play_mode": "solo",
            "brain": "astra", "model_path": "astra:炎", "focus_faction": "炎",
        })

    monkeypatch.setattr(ctrl, "get_status", status)
    page.wait_for("lastTaskMode === 'check' && byId('chkAutoNext').disabled")
    assert not page.eval_js("byId('chkAutoNext').checked")
    assert page.eval_js("selectedBrainConfig()") == original_selection
    page.view.resize(390, 844)
    page.wait_for("innerWidth === 390 && byId('toggleSetup').offsetHeight > 0")
    assert page.click("#toggleSetup")
    assert page.eval_js("!byId('topStop').hidden && !byId('topStop').disabled")
    assert page.click("#toggleSetup")
    assert page.eval_js("byId('topStop').hidden && !byId('btnStop').disabled")
    monkeypatch.setattr(ctrl, "get_status", original_status)
    page.wait_for("!byId('btnStart').disabled")

    def record_start(payload):
        received.append(payload)
        return False, "离线拦截"

    monkeypatch.setattr(ctrl, "start_task", record_start)
    for repeat in (False, True):
        assert page.set_value("#chkAutoNext", repeat)
        assert page.click("#btnStart")
        page.wait_for("!byId('btnStart').disabled")
        assert received[-1]["auto_next"] is repeat
        assert received[-1]["mode"] == "auto"
        assert received[-1]["strategy_id"] == "band_amiya"
        assert received[-1]["lock_strategy"] is True


def test_navigation_keeps_drafts_and_is_not_a_task(workbench):
    page, ctrl = workbench
    assert page.click("#btnRoiEditor")
    page.wait_for("byId('roiEditorDialog').open && byId('roiNodeCountHint').textContent !== '静帧预览'")
    page.eval_js("(() => {roiState.dirty = true; window.testRoi = roiState; window.previewId = roiRequestId})()")
    assert page.click("#dtabEditor")
    assert page.set_value("#edRound", 7)
    page.eval_js("history.back()")
    page.wait_for("activeMainTab === 'calibration' && location.hash === '#calibration'")
    assert page.eval_js("roiState === window.testRoi && roiState.dirty && roiRequestId === window.previewId")
    page.eval_js("history.forward()")
    page.wait_for("activeMainTab === 'editor' && byId('edRound').value === '7'")
    assert page.eval_js("byId('edMiniBoardGrid').children.length === 28")
    assert page.click("#tabPreset")
    assert page.eval_js("byId('presetBoardGrid').children.length === 28")
    assert page.click("#tabMain")
    assert ctrl.get_status()["status"] == "idle"
    assert page.eval_js("!byId('shotImg').hasAttribute('src')")


def test_start_once_and_reconnect(workbench, monkeypatch):
    page, ctrl = workbench
    received = []
    gate = threading.Event()

    def fake_start(payload):
        received.append(payload)
        gate.wait(4)
        return False, "测试拒绝启动"

    monkeypatch.setattr(ctrl, "start_task", fake_start)
    page.click("[data-mode=dry]")
    page.eval_js("(() => {byId('btnStart').click(); byId('btnStart').click(); startTask();})()")
    try:
        page.wait_for("byId('btnStart').disabled && pendingTask === 'start'")
    finally:
        gate.set()
    page.wait_for("!byId('btnStart').disabled")
    assert [p["mode"] for p in received] == ["dry"]
    page.wait_for("!pollingInFlight")
    page.eval_js("(() => {window.savedFetch=window.fetch; window.fetch=async()=>{throw Error('offline')}; pollStatus()})()")
    page.wait_for("byId('statusText').textContent === '服务断开' && byId('btnStart').disabled")
    page.eval_js("(() => {window.fetch=window.savedFetch; pollStatus()})()")
    page.wait_for("connected && !byId('btnStart').disabled")


@pytest.mark.parametrize("adb_mode", ["adb-generic", "adb-native"])
def test_generic_adb_instance_capture_manual_port_and_channel_switch(workbench, monkeypatch, adb_mode):
    page, ctrl = workbench
    received = []

    def fake_discover(*, generic=False):
        devices = [
            {"name": "模拟器一", "detail": "127.0.0.1:5555"},
            {"name": "模拟器二", "detail": "emulator-5556"},
        ]
        return {"ok": True, "adb": devices if generic else [], "win32": []}

    def fake_start(payload):
        received.append(payload)
        return False, "离线测试，不启动任务"

    # 抓帧和启动均走真实 HTTP 路由，只在启动子进程之前截获请求。
    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    monkeypatch.setattr(ctrl, "start_task", fake_start)
    assert page.click("[data-mode=dry]")
    assert page.click("#openSettings")
    assert page.set_value("#selDevice", adb_mode)
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 2")
    assert page.eval_js("!byId('genericAdbField').hidden")
    assert page.click("#deviceList .adb-instance:nth-child(2)")
    assert page.eval_js("byId('adbAddress').value") == "emulator-5556"
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnViewShot")
    assert page.click("#btnCapture")
    page.wait_for("!byId('btnCapture').disabled")
    assert page.click("#utilityDock .icon-btn")
    assert received == [
        {
            "mode": "check",
            "device": adb_mode,
            "adb_address": "emulator-5556",
            "reset_memory": False,
            "play_mode": "solo",
        }
    ]

    assert page.click("#openSettings")
    assert page.set_value("#adbAddress", " 62001 ")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert (received[1]["mode"], received[1]["device"], received[1]["play_mode"]) == ("dry", adb_mode, "solo")
    assert received[1]["adb_address"] == "62001"

    for channel in ("auto", "adb", "win32"):
        received.clear()
        assert page.click("#openSettings")
        assert page.set_value("#selDevice", channel)
        page.wait_for("byId('genericAdbField').hidden && !document.querySelector('.adb-instance')")
        assert page.click("#settingsDialog [aria-label='关闭设置']")
        assert page.click("#btnViewShot")
        assert page.click("#btnCapture")
        page.wait_for("!byId('btnCapture').disabled")
        assert page.click("#utilityDock .icon-btn")
        assert page.click("#btnStart")
        page.wait_for("!pendingTask && !byId('btnStart').disabled")
        assert [(p["mode"], p["device"], p["play_mode"]) for p in received] == [
            ("check", channel, "solo"),
            ("dry", channel, "solo"),
        ]
        assert all(not p.get("adb_address") for p in received)


def test_ldplayer9_select_instance_and_touch_for_capture_calibration_and_start(workbench, monkeypatch):
    page, ctrl = workbench
    received = []
    devices = [
        {"name": "雷电 9 #0", "detail": "emulator-5554"},
        {"name": "雷电 9 #1", "detail": "emulator-5556"},
    ]

    def fake_discover(*, ldplayer9=False, generic=False):
        return {"ok": True, "adb": devices if ldplayer9 else [], "win32": []}

    def fake_start(payload):
        received.append(payload)
        return False, "离线测试，不启动任务"

    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    monkeypatch.setattr(ctrl, "start_task", fake_start)
    assert page.click("[data-mode=dry]")
    assert page.click("#openSettings")
    assert page.click("[data-for=selDevice] .cselect-trigger")
    assert page.click("[data-for=selDevice] [data-value=ldplayer9]")
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 2")
    assert page.eval_js("byId('genericAdbField').hidden && !byId('ldTouchField').hidden")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnStart")
    assert "选择雷电" in page.eval_js("byId('toast').textContent")
    assert page.eval_js("!pendingTask && !byId('btnStart').disabled")
    assert page.click("#btnRoiEditor")
    assert page.click("#btnRoiGrab")
    page.wait_for("!byId('btnRoiGrab').disabled && byId('toast').textContent.includes('抓帧失败')")
    page.eval_js("closeRoiEditor()")
    assert not received

    assert page.click("#openSettings")
    assert page.click("#deviceList .adb-instance:nth-child(2)")
    assert page.click("[data-for=selLdTouch] .cselect-trigger")
    assert page.click("[data-for=selLdTouch] [data-value=maatouch]")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnViewShot")
    assert page.click("#btnCapture")
    page.wait_for("!byId('btnCapture').disabled")
    assert page.click("#utilityDock .icon-btn")
    assert page.click("#btnRoiEditor")
    assert page.click("#btnRoiGrab")
    page.wait_for("!byId('btnRoiGrab').disabled")
    page.eval_js("closeRoiEditor()")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert "离线测试" in page.eval_js("byId('toast').textContent")
    assert [p["mode"] for p in received] == ["check", "check", "dry"]
    assert all((p["device"], p["adb_address"], p["ld_touch"]) == ("ldplayer9", "emulator-5556", "maatouch")
               for p in received)

    # 已选实例下线，即使只剩一台也不替用户切换。重新进入雷电通道时才自动选唯一实例。
    devices.pop()
    assert page.click("#openSettings")
    page.eval_js("scanDevices()")
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 1")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert "重选" in page.eval_js("byId('deviceDetails').textContent")
    page.eval_js("captureFrame()")
    page.wait_for("!byId('btnCapture').disabled && byId('toast').textContent.includes('选择雷电')")
    assert len(received) == 3
    assert page.set_value("#selDevice", "adb-generic")
    assert page.eval_js("byId('ldTouchField').hidden && !byId('genericAdbField').hidden")
    assert page.eval_js("selectedDevice()") == {"device": "adb-generic", "adb_address": ""}
    assert page.set_value("#selDevice", "ldplayer9")
    page.wait_for("!!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.eval_js("selectedDevice()") == {
        "device": "ldplayer9", "adb_address": "emulator-5554", "ld_touch": "auto",
    }
    assert page.set_value("#selLdTouch", "minitouch")
    assert page.eval_js("selectedDevice().ld_touch") == "minitouch"
    assert page.set_value("#selDevice", "auto")
    assert page.eval_js("selectedDevice()") == {"device": "auto"}


def test_ldplayer9_late_scan_cannot_replace_new_device_selection(workbench, monkeypatch):
    page, ctrl = workbench
    started, release = threading.Event(), threading.Event()

    def fake_discover(*, ldplayer9=False, generic=False):
        if ldplayer9:
            started.set()
            release.wait(5)
            devices = [{"name": "雷电 9", "detail": "emulator-5554"}]
        else:
            devices = [{"name": "其他模拟器", "detail": "127.0.0.1:62001"}]
        return {"ok": True, "adb": devices, "win32": []}

    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    assert page.click("#openSettings")
    try:
        page.eval_js("""(() => {
            byId('selDevice').value = 'ldplayer9';
            scanDevices().then(() => {window.ldScanDone = true});
        })()""")
        # 用例与 WebEngine 共用 Qt 线程，等待请求送达时仍需派发事件。
        deadline = time.monotonic() + 2
        while not started.is_set() and time.monotonic() < deadline:
            page.pump_events(20)
        assert started.is_set()
        assert page.set_value("#selDevice", "adb-generic")
        page.wait_for("byId('deviceList').textContent.includes('62001')")
        assert page.click("#deviceList .adb-instance")
    finally:
        release.set()
    page.wait_for("window.ldScanDone")
    assert page.eval_js("selectedDevice()") == {"device": "adb-generic", "adb_address": "127.0.0.1:62001"}
    assert page.eval_js("byId('deviceList').textContent.includes('62001') && byId('ldTouchField').hidden")


def test_preview_sparse_and_empty_frames(workbench):
    page, ctrl = workbench
    state = {
        "ts": 10, "board": {}, "ocr": {"hp": 18, "money": 19, "round": 5},
        "preview": {"money": 19, "money_after_refresh": 17, "actions": ["刷新商店"],
                    "reason": "等待新画面", "decision": {"round": 5, "label": "刷新商店", "reason": "继续搜牌"}},
        "shop": [{"slot": 5, "name": "镜匠"}],
        "bench_slots": [{"slot": 8, "name": "伊桑"}],
        "equip_slots": [{"slot": 4, "name": "坚守盾牌"}],
    }
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    assert page.click("#btnDetails")
    page.wait_for("byId('memShopGrid').children[5].textContent.includes('镜匠')")
    assert page.eval_js("byId('previewInfo').textContent.includes('17 金') && byId('kpiMoney').textContent.includes('19 金')")
    assert page.eval_js("byId('memBenchGrid').children[8].textContent.includes('伊桑')")
    assert page.eval_js("byId('memEquipGrid').children[4].textContent.includes('坚守盾牌')")
    ctrl.ai_state_file.write_text(json.dumps({"ts": 11, "board": {}}), encoding="utf-8")
    page.wait_for("byId('previewInfo').hidden && document.querySelectorAll('.stock .empty').length === 21")
    assert page.eval_js("byId('kpiHp').textContent") == "-"


def test_quick_reserve_placement_and_save(workbench):
    page, ctrl = workbench
    page.click("#tabPreset")
    page.set_value("#quickOperator", "截云")
    page.click("#quickMatches button")
    assert page.eval_js("presetDraft.reserve_ops") == ["截云"]
    page.eval_js("onPresetCellClick(0,0)")
    assert page.eval_js("presetDraft.units.map(u=>u.name)") == ["截云"]
    page.set_value("#inpPresetName", "离线测试")
    page.click("#btnSaveAndGo")
    page.wait_for("activeMainTab === 'main' && activePresetLive?.name === '离线测试'")
    assert ctrl.get_status()["active_preset"]["units"][0]["name"] == "截云"
    assert ctrl.get_status()["status"] == "idle"


def test_unconfirmed_legacy_map_does_not_leak_into_details_or_editor(workbench):
    page, ctrl = workbench
    # 旧版影子账本会把沙漠图编号写进未锁定的快照。
    state = {"ts": 30, "match": {"map_id": "m02", "map_locked": False}, "ocr": {"round": 1},
             "board": {"cells": [{"col": 2, "row": 2, "terrain_kind": "route", "planned_unit": "卡达"}]}}
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    assert page.click("#btnDetails")
    page.wait_for("byId('memSummaryBar').textContent.includes('待识别')")
    assert page.eval_js("!byId('memSummaryBar').textContent.includes('m02') && !byId('edMapId').value")
    assert page.eval_js("!byId('currentRoster').textContent.includes('卡达')")
    state.update(ts=31, match={"map_id": "m11", "map_locked": True}, board={"cells": []})
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    page.wait_for("byId('memSummaryBar').textContent.includes('雪原（冰面）')")
    assert page.eval_js("byId('memSummaryBar').textContent.includes('已锁')")
    assert page.click("#utilityDock .icon-btn")
    assert page.click("#dtabEditor")
    assert page.click("button[onclick='loadMemoryToEditor(true)']")
    assert page.eval_js("""document.querySelector('#edMiniBoardGrid [data-xy="1,2"]').classList.contains('t-high')
                       && document.querySelector('#edMiniBoardGrid [data-xy="2,2"]').classList.contains('t-obstacle')""")


def test_switch_model_modes_and_independent_engines(workbench, monkeypatch):
    page, ctrl = workbench
    starts = []

    def capture(config):
        starts.append(config)
        return False, "离线校验"

    monkeypatch.setattr(ctrl, "start_task", capture)
    page.eval_js("""(() => {
        availableModels = [
          {id:"models/test.onnx", name:"test.onnx", display_name:"测试模型", exists:true, obs_dim:2119},
          {id:"pivot_solo", display_name:PIVOT_MODEL_META.pivot_solo.display_name, exists:true},
          {id:ALPHAARK_MODEL_ID, display_name:"AlphaArk", exists:true}
        ];
        coopModels = [
          {id:"models/test.onnx", name:"test.onnx", display_name:"测试模型", exists:true, obs_dim:2119},
          {id:ALPHAARK_MODEL_ID, display_name:"AlphaArk", exists:true}
        ];
        setBrainZone("solo", "models/test.onnx");
    })()""")
    get_config = lambda: page.eval_js("selectedBrainConfig()")
    assert get_config()["decision_mode"] == "model"
    assert (get_config()["play_mode"], get_config()["zone"], get_config()["coop"]) == ("solo", "solo", False)
    assert page.eval_js("document.body.classList.contains('decision-model-raw')")
    hint = "document.querySelector('[data-mode=auto] small').textContent"
    assert page.eval_js("byId('chkForceContinue').checked")
    assert page.eval_js(hint) == "遇障强制继续"
    page.eval_js("byId('chkForceContinue').click()")
    page.wait_for(f"{hint} === '异常时暂停'")
    assert ctrl.get_manual_control()["force_continue"] is False
    page.eval_js("byId('chkForceContinue').click()")
    page.wait_for(f"{hint} === '遇障强制继续'")
    assert ctrl.get_manual_control()["force_continue"] is True
    assert page.set_value("#selModel", "pivot_solo")
    assert page.eval_js("byId('selDecisionMode').disabled")
    assert get_config()["decision_mode"] == "assisted"
    assert page.set_value("#selModel", "models/test.onnx")
    assert get_config()["decision_mode"] == "model"
    assert page.set_value("#selDecisionMode", "assisted")
    assert page.click("#btnStart")
    page.wait_for("!byId('btnStart').disabled")
    assert starts[-1]["decision_mode"] == "assisted" and starts[-1]["play_mode"] == "solo"
    assert page.set_value("#selBrain", "astra")
    assert "decision_mode" not in get_config()
    assert page.set_value("#selBrain", "onnx")
    assert get_config()["decision_mode"] == "assisted"
    assert page.set_value("#selDecisionMode", "model")
    assert page.click("#btnStart")
    page.wait_for("!byId('btnStart').disabled")
    assert starts[-1]["decision_mode"] == "model" and starts[-1]["play_mode"] == "solo"

    # alphaark-only 隐藏模型与分区切换控件并锁定 alphaark，但非 soloPackage 下仍允许联机模式
    page.eval_js("""(() => {
        document.body.classList.add("alphaark-only");
        setBrainZone("coop","pivot_coop");
    })()""")
    config = get_config()
    assert (config["play_mode"], config["zone"], config["coop"], config["model_path"]) == (
        "coop", "coop", True, "alphaark",
    )
    assert "decision_mode" not in config
    assert isinstance(config.get("strategy_fallbacks"), list) and len(config["strategy_fallbacks"]) >= 1
    assert page.eval_js("!byId('fieldDecisionMode').offsetWidth && !byId('brainZoneSwitch').offsetWidth")

    # data-solo-package="true"（单人独立包）才把联机请求强制钳回 solo
    index_html = ctrl.ui_dir / "index.html"
    html_src = index_html.read_text(encoding="utf-8")
    assert "<body>" in html_src
    index_html.write_text(
        html_src.replace("<body>", '<body data-solo-package="true">', 1),
        encoding="utf-8",
    )
    base_url = page.view.url().toString().split("?", 1)[0]
    assert page.open(base_url + "?solo_pkg=1")
    page.wait_for("connected && metadataReady && soloPackage === true && !byId('btnStart').disabled")
    page.eval_js("""(() => {
        availableModels = [
          {id:"models/test.onnx", name:"test.onnx", display_name:"测试模型", exists:true, obs_dim:2119},
          {id:ALPHAARK_MODEL_ID, display_name:"AlphaArk", exists:true}
        ];
        coopModels = [...availableModels];
        setBrainZone("coop", "models/test.onnx");
    })()""")
    solo_pkg_cfg = get_config()
    assert (solo_pkg_cfg["play_mode"], solo_pkg_cfg["zone"], solo_pkg_cfg["coop"], solo_pkg_cfg["model_path"]) == (
        "solo", "solo", False, "models/test.onnx",
    )
    assert "strategy_fallbacks" not in solo_pkg_cfg
    page.eval_js("""(() => {
        document.body.classList.add("alphaark-only");
        setBrainZone("coop", "pivot_coop");
    })()""")
    solo_aa_cfg = get_config()
    assert (solo_aa_cfg["play_mode"], solo_aa_cfg["zone"], solo_aa_cfg["coop"], solo_aa_cfg["model_path"]) == (
        "solo", "solo", False, "alphaark",
    )
    assert "decision_mode" not in solo_aa_cfg and "strategy_fallbacks" not in solo_aa_cfg


def test_classic_calibration_frozen_frame_pixel_preview_and_cancel(workbench, monkeypatch):
    import cv2
    import numpy as np

    page, ctrl = workbench
    img = np.full((720, 1280, 3), 33, np.uint8)
    cv2.rectangle(img, (1100, 519), (1274, 713), (153, 174, 31), 2)
    img = np.pad(img, ((40, 40), (0, 0), (0, 0)))
    ctrl.debug_img.parent.mkdir(exist_ok=True, parents=True)
    ctrl.debug_img.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    assert page.click("#btnRoiEditor")
    page.wait_for("document.querySelectorAll('#roiCrops canvas').length === 12")
    assert page.eval_js("[roiState.frameW, roiState.frameH, roiState.activeKey]") == [1280, 800, "classic_cards"]
    assert page.eval_js("roiState.autoViewport") == [0, 0.05, 1, 0.9]
    original_token = page.eval_js("roiState.frameId")
    original_x = page.eval_js("roiState.classic.cards[0].name[0]")
    def read_draft(raw):
        assert raw["frame_id"] == original_token and not raw["config"]["rois"]
        return {"ok": True, "frame_id": original_token, "money": 0, "round_num": 7, "hp": 25,
                "map_id": "m03", "board": [[0, 2], [2, 3]],
                "hand": ["occluded"] * 5 + ["none"] * 4 + ["occupied"], "equip": ["none"] * 5,
                "slots": [{"name": "截云" if n == 5 else "", "price": 0 if n == 5 else None,
                           "uncertain": n == 3, "selected": n == 4} for n in range(6)]}

    monkeypatch.setattr(ctrl._roi_preview, "read_draft", read_draft)
    assert page.click("#roiRead")
    page.wait_for("byId('roiCrops').querySelectorAll('.roi-read-value').length === 6")
    assert page.eval_js("byId('roiReadSummary').textContent.includes('资金 0')")
    assert page.eval_js("Array.from(document.querySelectorAll('.roi-read-value'), el => el.textContent)") == [
        "—", "—", "—", "待核对", "已选中", "截云 · 0 金",
    ]
    assert page.click("[data-guide=hand]")
    assert page.eval_js("byId('roiReadSummary').textContent") == "检出占用 1 格 · 遮挡 5 格"
    assert page.click("[data-guide=board]")
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample.is-occupied').length") == 2
    assert page.click("[data-guide=labels]")
    page.click("#roiUnitPixel")
    assert page.click("#roiZoom")
    assert page.eval_js("byId('roiStageInner').offsetWidth") == 1280
    ctrl.debug_img.write_bytes(cv2.imencode(".png", img[40:760])[1].tobytes())
    page.eval_js("""byId('roiStageInner').dispatchEvent(
        new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}))""")
    page.wait_for(f"roiState.classic.cards[0].name[0] === {original_x + 1}")
    assert page.eval_js("byId('roiCrops').querySelectorAll('.roi-read-value').length === 0")
    assert page.eval_js("byId('roiReadSummary').textContent.includes('重新试读')")
    assert page.eval_js("roiState.frameId") == original_token
    assert page.eval_js("byId('roiStageImg').naturalHeight") == 800
    assert not ctrl.roi_file.exists()
    assert page.click('[data-guide=confirm]')
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 6
    assert page.click('[data-guide=controls]')
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 2
    assert page.click("[data-guide=hand]")
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 10
    assert page.click("[data-guide=equip]")
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 5
    assert page.click("[data-guide=board]")
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample').length") == 28
    assert page.eval_js("document.querySelectorAll('.roi-cell-boundary').length") == 28
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample.is-occupied').length") == 0
    assert page.click("#btnRoiCamCol")
    page.wait_for("byId('roiInX').disabled && byId('btnRoiResetNode').disabled")
    assert page.eval_js("document.querySelectorAll('.roi-handle').length") == 0
    assert page.click("#btnRoiCamExp")
    page.wait_for("!byId('roiInX').disabled")
    assert page.click("#btnRoiSave")
    page.wait_for("!byId('roiEditorDialog').open")
    saved = ctrl.roi_file.read_bytes()
    assert "classic_cards" in json.loads(saved)["rois"]
    assert page.click("#btnRoiEditor")
    page.wait_for("roiState.frameH === 720 && byId('roiStageImg').naturalHeight === 720")
    assert page.eval_js("roiState.frameId") != original_token
    page.eval_js("resetAllRoiNodes()")
    assert page.eval_js("roiState.dirty && !Object.keys(roiDraftConfig().rois).length")
    page.eval_js("closeRoiEditor()")
    page.wait_for("!byId('roiEditorDialog').open")
    assert ctrl.roi_file.read_bytes() == saved


@pytest.mark.parametrize("pending", ["close", "save", "capture"])
def test_calibration_reopen_ignores_events_from_previous_visit(workbench, pending):
    """关闭后立即重开，旧的 close 事件、保存回执、抓帧回执都不得改动新校准页。"""
    import cv2
    import numpy as np

    page, ctrl = workbench
    ctrl.debug_img.parent.mkdir(exist_ok=True, parents=True)

    def snapshot(height):
        img = np.full((height, 1280, 3), 81, np.uint8)
        ctrl.debug_img.write_bytes(cv2.imencode(".png", img)[1].tobytes())

    snapshot(800)
    assert page.click("#btnRoiEditor")
    page.wait_for("roiState.frameH === 800 && byId('roiStageImg').naturalHeight === 800")
    snapshot(720)
    if pending == "close":
        # close() 立即清除 open 属性，浏览器稍后才派发 close 事件。
        page.eval_js("""(() => {
            const dlg = byId('roiEditorDialog');
            dlg.addEventListener('close', () => { window.oldRoiClosed = true; }, {once:true});
            roiState.zoom = true;
            closeRoiEditor();
            openRoiEditor();
            window.reopenedRoiId = roiRequestId;
        })()""")
        page.wait_for("window.oldRoiClosed === true")
        assert page.eval_js("roiRequestId === window.reopenedRoiId && !roiState.zoom")
    else:
        # 只模拟旧请求的回执。抓帧不接触设备，保存也不写入配置。
        page.eval_js("window.pendingRoiKind = " + json.dumps(pending))
        assert page.eval_js("""(() => {
            const net = window.fetch.bind(window);
            window.unexpectedPreview = false;
            window.fetch = (url, options) => {
                if (url === '/api/roi-config/preview') window.unexpectedPreview = true;
                if (options?.method === 'POST' && ['/api/roi-config', '/api/capture-frame'].includes(url)) {
                    return new Promise(resolve => {
                        window.completeOldRoi = () => resolve({ok:true, json:async () => ({
                            ok:true, frame:{id:'old', width:1280, height:800, has_screenshot:true}
                        })});
                    });
                }
                return net(url, options);
            };
            const old = window.pendingRoiKind === 'save' ? saveRoiConfig() : captureFreshRoiFrame();
            old.then(() => { window.oldRoiDone = true; });
            closeRoiEditor();
            return typeof window.completeOldRoi === 'function';
        })()""")
        page.wait_for("activeMainTab === 'main' && !byId('roiEditorDialog').open")
        assert page.click("#btnRoiEditor")
    page.wait_for("roiState.frameH === 720 && byId('roiStageImg').naturalHeight === 720")
    token = page.eval_js("roiState.frameId")
    if pending != "close":
        page.eval_js("window.completeOldRoi()")
        page.wait_for("window.oldRoiDone === true")
        assert not page.eval_js("window.unexpectedPreview")
    assert page.eval_js("byId('roiEditorDialog').open && activeMainTab === 'calibration'")
    assert page.eval_js("roiState.frameId") == token
    assert not ctrl.roi_file.exists()


def test_strategy_dropdown_reflows_after_rail_resize(workbench):
    page, _ = workbench
    page.view.resize(800, 844)
    page.wait_for("innerWidth === 800")
    if page.eval_js("byId('toggleSetup').getAttribute('aria-expanded') === 'false'"):
        assert page.click("#toggleSetup")
    page.wait_for("byId('launchSettings').offsetWidth > 550")
    page.eval_js("byId('selStrategy').add(new Option('战术策略名称'.repeat(12), 'long-example'))")
    assert page.click("[data-for=selStrategy] .cselect-trigger")
    page.wait_for("byId('selStrategy')._cselect.menu.offsetWidth >= 350")
    page.view.resize(1024, 720)
    page.wait_for("innerWidth === 1024 && byId('launchSettings').offsetWidth < 340")
    page.pump_events(300)
    assert page.eval_js("""(() => {
        const box = byId("launchSettings").getBoundingClientRect();
        const {trigger, menu} = byId("selStrategy")._cselect;
        const rect = menu.getBoundingClientRect();
        return rect.left >= box.left && rect.right <= box.right && menu.offsetWidth > trigger.offsetWidth;
    })()""")
    # 在窄屏折叠期间触发键盘开单，再回到桌面宽度，不应沿用零宽的测量结果。
    page.eval_js("(() => { closeAllCustomSelects(); byId('toggleSetup').setAttribute('aria-expanded','false'); })()")
    page.view.resize(390, 844)
    page.wait_for("innerWidth === 390 && byId('launchSettings').offsetWidth === 0")
    assert page.click("[data-for=selStrategy] .cselect-trigger")
    page.view.resize(1380, 900)
    page.wait_for("innerWidth === 1380 && byId('launchSettings').offsetHeight > 0")
    page.wait_for("byId('selStrategy')._cselect.menu.offsetWidth > byId('selStrategy')._cselect.trigger.offsetWidth")
    assert page.click("[data-for=selStrategy] .cselect-trigger")
    assert page.eval_js("byId('selStrategy')._cselect.menu.offsetWidth === 0")


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionAbortedError, ConnectionResetError, PermissionError])
def test_response_handles_disconnected_workbench_only(error):
    from unittest.mock import Mock
    from web_ui import create_server

    with create_server("127.0.0.1", 0, controller=Mock()) as server:
        handler = server.RequestHandlerClass
        obj = object.__new__(handler)
        obj.send_response = Mock()
        obj.send_header = Mock()
        obj.end_headers = Mock()
        obj.wfile = Mock()
        obj.close_connection = False
        obj.wfile.write.side_effect = error("模拟发送中断")
        if error is PermissionError:
            with pytest.raises(PermissionError):
                obj._send_json({"status": "running"})
            return
        obj._send_json({"status": "running"})
        assert obj.close_connection
        obj.close_connection = False
        obj.end_headers.side_effect = error("模拟断开")
        obj._send_bytes(b"abc", "image/png")
        assert obj.close_connection
        obj.wfile.write.assert_called_once()


def test_community_ui_reuse_install_verify_and_hides_unlicensed(
    tmp_path, live_server_factory, qt_browser, monkeypatch
):
    """验证社区页零下载复用、安装后校验、无许可与非 HTTPS 条目隐藏安装按钮且无敏感路径泄露。"""
    import hashlib
    from agent import model_catalog as catalog

    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    cache_dir = tmp_path / "community_cache"
    weights = b"cached-community-weights-payload"
    sha = hashlib.sha256(weights).hexdigest()
    local_file = cache_dir / "cached_demo" / "data" / "weights.bin"
    local_file.parent.mkdir(parents=True)
    local_file.write_bytes(weights)
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(catalog, "download_community", lambda *args: pytest.fail("禁止触发网络下载"))
    monkeypatch.setattr(catalog, "download", lambda *args: pytest.fail("禁止触发网络下载"))

    manifest = json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T00:00:00Z",
        "pack_count": 3,
        "packs": [
            {
                "pack_id": "cached_demo",
                "name": "本地缓存示例",
                "source_repo": "author/cached",
                "release_tag": "v1.0.0",
                "integration_mode": "pytorch_checkpoint",
                "auto_download_default": True,
                "code_license": "MIT",
                "weights_license": "MIT",
                "runtime_notes": "测试本地零下载复用",
                "files": [{
                    "local_relpath": "data/weights.bin",
                    "size_bytes": len(weights),
                    "sha256": sha,
                    "url": "https://github.com/author/cached/releases/download/v1.0.0/weights.bin",
                }],
            },
            {
                "pack_id": "private_url_demo",
                "name": "私有协议示例",
                "source_repo": "author/private",
                "release_tag": "v1.0.0",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "weights_license": "MIT",
                "runtime_notes": "测试非安全地址禁止获取",
                "files": [{
                    "local_relpath": "data/model.onnx",
                    "size_bytes": 5,
                    "sha256": "a" * 64,
                    "url": "file:///private/secret.onnx",
                }],
            },
            {
                "pack_id": "unlicensed_demo",
                "name": "无许可示例",
                "source_repo": "author/unlicensed",
                "release_tag": "v1.0.0",
                "integration_mode": "pytorch_checkpoint",
                "auto_download_default": False,
                "code_license": "NONE",
                "weights_license": "未声明",
                "runtime_notes": "测试无许可禁止获取",
                "files": [{
                    "local_relpath": "data/no_license.bin",
                    "size_bytes": 12,
                    "sha256": "b" * 64,
                    "url": "https://github.com/author/unlicensed/releases/download/v1.0.0/no_license.bin",
                }],
            },
        ],
    }).encode("utf-8")

    server = live_server_factory(tmp_path)
    ctrl, page = server["controller"], qt_browser
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    ctrl.model_feeds.automatic = False
    with ctrl.library.connect() as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS model_feeds (source TEXT PRIMARY KEY, "
            "checked INTEGER, body BLOB, seen TEXT)"
        )
        db.execute(
            "INSERT OR REPLACE INTO model_feeds VALUES(?,?,?,?)",
            ("community", 1735344000, manifest, "{}"),
        )

    assert page.open(server["base_url"] + "/")
    page.wait_for("connected && metadataReady && !byId('btnStart').disabled")
    assert page.click(".library-open")
    page.wait_for("!byId('libraryFilters').querySelector('[data-filter=\"community\"]').hidden")
    assert page.click("#libraryFilters [data-filter='community']")
    page.wait_for("byId('libraryRows').querySelectorAll('[data-community-id]').length === 3")

    # 1) 本地命中包出现「可零下载复用」与「复用并登记」按钮。
    cached_text = page.eval_js("byId('libraryRows').querySelector('[data-community-id=\"cached_demo\"]').textContent")
    assert "可零下载复用" in cached_text and "复用并登记" in cached_text

    # 2) file:///private 合成包不出现「安装」或「复用并登记」按钮。
    priv_text = page.eval_js("byId('libraryRows').querySelector('[data-community-id=\"private_url_demo\"]').textContent")
    assert "安装" not in priv_text and "复用并登记" not in priv_text

    # 3) 无许可包显示「未声明许可」且不出现「安装」或「复用并登记」按钮。
    unlic_text = page.eval_js("byId('libraryRows').querySelector('[data-community-id=\"unlicensed_demo\"]').textContent")
    assert "未声明许可" in unlic_text and "安装" not in unlic_text and "复用并登记" not in unlic_text

    # 检查 API 与 DOM 绝无敏感路径或 file:// 泄露。
    api_resp = server["client"].get("/api/model-library")
    assert api_resp.status_code == 200
    api_dump = json.dumps(api_resp.json(), ensure_ascii=False)
    dom_dump = page.eval_js("document.body.innerText")
    for leaked in ("file://", str(cache_dir), str(tmp_path), "private/secret.onnx"):
        assert leaked not in api_dump
        assert leaked not in dom_dump

    # 点击「复用并登记」后零网络落盘，状态切换为「权重已落盘」并出现「校验」按钮。
    assert page.click("[data-community-id='cached_demo'] button.btn-primary")
    page.wait_for(
        "byId('libraryRows').querySelector('[data-community-id=\"cached_demo\"]').textContent.includes('权重已落盘') && "
        "byId('libraryRows').querySelector('[data-community-id=\"cached_demo\"]').textContent.includes('校验')",
        timeout_sec=10,
    )
    assert page.click("[data-community-id='cached_demo'] button")
    page.wait_for("byId('libraryNotice').textContent.includes('校验通过')", timeout_sec=10)
    assert not ctrl._proc and not ctrl._model_job["busy"] and not page.console_errors
