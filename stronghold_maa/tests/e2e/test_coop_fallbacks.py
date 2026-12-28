"""用离屏工作台验证联机备选、开局策略下拉框和启动参数一致。"""
import time
from types import SimpleNamespace


def test_coop_notice_only_shows_during_active_fresh_task(live_server, qt_browser, monkeypatch):
    controller = live_server["controller"]
    state = {"phase": "联机重连中", "ts": time.time()}
    monkeypatch.setattr(controller, "get_ai_memory_state", lambda: state.copy())
    with controller._lock:
        monkeypatch.setattr(controller, "_proc", SimpleNamespace(poll=lambda: None))
        controller._current_cfg = {"mode": "auto", "play_mode": "coop", "model_path": "alphaark"}
        controller._task_started_at = time.time() - 90
        controller._status = "running"
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("byId('statusText').textContent === '联机重连中'")
    state["phase"] = "联机限制提示"
    qt_browser.wait_for("byId('statusText').textContent === '联机限制提示'")
    state["ts"] = time.time() - 60
    qt_browser.wait_for("byId('statusText').textContent === '运行中'")
    state.update(ts=time.time(), phase="联机重连中")
    qt_browser.wait_for("byId('statusText').textContent === '联机重连中'")
    controller._current_cfg["play_mode"] = "solo"
    qt_browser.wait_for("byId('statusText').textContent === '运行中'")
    state["ts"] = time.time() - 3
    controller._current_cfg["play_mode"] = "coop"
    qt_browser.wait_for("byId('statusText').textContent === '联机重连中'")
    controller._task_started_at = time.time()
    qt_browser.wait_for("byId('statusText').textContent === '运行中'")
    controller._proc = None
    qt_browser.wait_for("byId('statusText').textContent === '待命中'")
    assert controller.get_status()["task_started_at"] is None
    assert not qt_browser.console_errors


def test_coop_repeat_hint_tracks_mode_and_switch(live_server, qt_browser):
    ui = qt_browser
    assert ui.open(live_server["base_url"] + "/")
    ui.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    ui.eval_js("selectMode('auto')")
    ui.eval_js("setBrainZone('coop', 'alphaark')")
    assert ui.set_value("#chkAutoNext", True)
    ui.wait_for("byId('repeatHint').textContent === '自动搜寻队友'")
    assert ui.eval_js("byId('chkAutoNext').title.includes('当前难度')")
    assert ui.set_value("#chkAutoNext", False)
    ui.wait_for("byId('repeatHint').textContent === '结算后停止'")
    assert ui.set_value("#chkAutoNext", True)
    ui.eval_js("setBrainZone('solo', 'alphaark')")
    ui.wait_for("byId('repeatHint').textContent === '优先沿用上局策略'")
    assert not ui.console_errors


def test_coop_disabled_strategy_stays_disabled(live_server, qt_browser):
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("setBrainZone('coop', 'alphaark')")
    qt_browser.eval_js("resetCoopFallbacks()")
    assert qt_browser.eval_js("selectedBrainConfig().model_path") == "alphaark"
    assert qt_browser.click("#coopFallbackTitle")
    assert qt_browser.eval_js("byId('coopInlineCard').open && byId('coopFallbackChips').offsetHeight > 0")
    assert qt_browser.set_value("#selStrategy", "band_amiya")
    assert qt_browser.eval_js("byId('selStrategy').value") == "band_amiya"
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert qt_browser.eval_js("byId('selStrategy').value") == ""
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")
    assert "band_amiya" not in qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")

    # 取消勾选复奏后，原版 AlphaArk 仍正常运行其余启用策略，且不强锁复奏；重新启用需点击恢复默认
    assert qt_browser.click("#coopFallbackChips button[title^='band_bonus']")
    saved = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert saved and "band_bonus" not in saved
    assert qt_browser.eval_js("document.getElementById('chkCoopModelHandoff') === null")

    # 人工锁定策略刷：即使锁定某策略，也只将本次请求 strategy_fallbacks 锁定为 [explicit]，不篡改已保存列表
    assert qt_browser.set_value("#selStrategy", "band_damaztic")
    assert qt_browser.set_value("#chkLockStrategy", True)
    locked_cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert locked_cfg["lock_strategy"] is True
    assert locked_cfg["strategy_fallbacks"] == ["band_damaztic"]
    assert qt_browser.set_value("#chkLockStrategy", False)
    assert qt_browser.set_value("#selStrategy", "")

    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("""syncCoopConfigFromStatus({
        play_mode: "coop", model_path: "alphaark", strategy_fallbacks: ["band_bonus"]
    }, false)""")
    assert qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks") == saved

    qt_browser.eval_js("setBrainZone('coop', 'alphaark_bloodwolf')")
    cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert cfg["model_path"] == "alphaark_bloodwolf"
    options = qt_browser.eval_js("Array.from(byId('selStrategy').options, o => o.value).filter(Boolean)")
    assert options and set(cfg["strategy_fallbacks"]) <= set(options)
    assert "band_bonus" in options
    # 停用血狼某备选后，该策略从下拉框移除且不出现在启动备选链中
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")
    assert "band_amiya" not in qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")


def test_onnx_explicit_strategy_does_not_reenable_disabled_fallback(live_server, qt_browser):
    url = live_server["base_url"] + "/"
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("setBrainZone('coop', coopModels.find(m => m.id.endsWith('.onnx')).id)")
    qt_browser.eval_js("resetCoopFallbacks()")
    defaults = qt_browser.eval_js("selectedBrainConfig()")
    assert "band_kjerag2" not in defaults["strategy_fallbacks"]
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert qt_browser.set_value("#selStrategy", "band_kjerag2")
    cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert cfg["strategy_fallbacks"][0] == "band_kjerag2"
    assert "band_amiya" not in cfg["strategy_fallbacks"]
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")

    # 重载后即使收到已经结束的旧任务状态，也不能覆盖本地取消的选项；已持久化的手动首选策略保留在首位，清空后恢复纯启用备选列表。
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("""syncCoopConfigFromStatus({
        play_mode: "coop", model_path: byId("selModel").value,
        strategy_fallbacks: defaultFallbacksForModelId(byId("selModel").value)
    }, false)""")
    reloaded = qt_browser.eval_js("selectedBrainConfig()")
    expected_without_amiya = [sid for sid in defaults["strategy_fallbacks"] if sid != "band_amiya"]
    assert reloaded["model_path"] == defaults["model_path"]
    assert qt_browser.eval_js("byId('selStrategy').value") == "band_kjerag2"
    assert "band_amiya" not in reloaded["strategy_fallbacks"]
    assert reloaded["strategy_fallbacks"] == ["band_kjerag2", *expected_without_amiya]
    assert qt_browser.set_value("#selStrategy", "")
    assert qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks") == expected_without_amiya


def test_coop_extra_fallback_selector_persistence_and_grouped_all_61_strategies(live_server, qt_browser):
    """验证全 61 策略 <optgroup> 分组展示、单人仅联机标注、联机通过 #selCoopExtraFallback 追加/持久化/移出/恢复默认。"""
    url = live_server["base_url"] + "/"
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")

    # 1) 单人模式下 #selStrategy 与 #edStrategyId 均按 <optgroup> 完整展示全 61 官方策略，且 band_protect 标注「仅联机」
    qt_browser.eval_js("setBrainZone('solo', 'alphaark')")
    solo_groups = qt_browser.eval_js(
        "Array.from(byId('selStrategy').querySelectorAll('optgroup'), g => g.label)"
    )
    assert solo_groups == ["推荐优先", "核心阵营策略", "通用被动策略", "通用主动/混合策略"]
    solo_opts = qt_browser.eval_js(
        "Array.from(byId('selStrategy').options, o => o.value).filter(Boolean)"
    )
    assert len(solo_opts) == 61 and len(set(solo_opts)) == 61
    ed_opts = qt_browser.eval_js(
        "Array.from(byId('edStrategyId').options, o => o.value).filter(Boolean)"
    )
    assert len(ed_opts) == 61 and len(set(ed_opts)) == 61
    protect_solo_text = qt_browser.eval_js(
        "byId('selStrategy').querySelector('option[value=\"band_protect\"]')?.textContent || ''"
    )
    assert "仅联机" in protect_solo_text

    # 2) 切联机模式：band_protect 不再显示「仅联机」；通过 #selCoopExtraFallback 追加非默认策略 band_ursus 与 band_closeout
    qt_browser.eval_js("setBrainZone('coop', 'alphaark')")
    qt_browser.eval_js("resetCoopFallbacks()")
    protect_coop_text = qt_browser.eval_js(
        "byId('selStrategy').querySelector('option[value=\"band_protect\"]')?.textContent || ''"
    )
    assert protect_coop_text and "仅联机" not in protect_coop_text

    base_fallbacks = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert "band_ursus" not in base_fallbacks and "band_closeout" not in base_fallbacks

    assert qt_browser.set_value("#selCoopExtraFallback", "band_ursus")
    assert qt_browser.set_value("#selCoopExtraFallback", "band_closeout")

    after_add = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert after_add[-2:] == ["band_ursus", "band_closeout"]
    assert qt_browser.eval_js("Boolean(document.querySelector('#coopFallbackChips button.is-extra[title^=\"band_ursus\"]'))")
    assert qt_browser.eval_js("Boolean(document.querySelector('#coopFallbackChips button.is-extra[title^=\"band_closeout\"]'))")
    assert not qt_browser.eval_js("Boolean(byId('selCoopExtraFallback').querySelector('option[value=\"band_ursus\"]'))")
    assert not qt_browser.eval_js("Boolean(byId('selCoopExtraFallback').querySelector('option[value=\"band_closeout\"]'))")

    # 3) 跨重载持久化（且不被已结束旧任务状态覆盖）
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("""syncCoopConfigFromStatus({
        play_mode: "coop", model_path: "alphaark", strategy_fallbacks: ["band_bonus"]
    }, false)""")
    reloaded_fb = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert "band_ursus" in reloaded_fb and "band_closeout" in reloaded_fb
    assert qt_browser.eval_js("Boolean(document.querySelector('#coopFallbackChips button.is-extra[title^=\"band_ursus\"]'))")
    assert qt_browser.eval_js("Boolean(document.querySelector('#coopFallbackChips button.is-extra[title^=\"band_closeout\"]'))")

    # 4) 点击额外芯片移出 band_closeout，剩余 band_ursus 保留且 band_closeout 回到追加下拉器
    assert qt_browser.click("#coopFallbackChips button.is-extra[title^='band_closeout']")
    after_remove = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert "band_closeout" not in after_remove
    assert "band_ursus" in after_remove
    assert qt_browser.eval_js("Boolean(byId('selCoopExtraFallback').querySelector('option[value=\"band_closeout\"]'))")

    # 5) 点击「恢复默认」清空全部额外策略，恢复模型默认顺位
    assert qt_browser.click("#coopFallbackBox button.coop-link-btn")
    after_reset = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert after_reset == base_fallbacks
    assert qt_browser.eval_js("document.querySelectorAll('#coopFallbackChips button.is-extra').length") == 0
    assert qt_browser.eval_js("Boolean(byId('selCoopExtraFallback').querySelector('option[value=\"band_ursus\"]'))")
