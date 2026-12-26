"""Settings persist in the console, but never override an explicit OCR or replay choice."""
import shutil

from .harness import MAA_ROOT


def test_node_engine_opt_in_restore_and_missing_components(tmp_path, live_server_factory, qt_browser, monkeypatch):
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    probe = {"ok": True, "capturer_ready": True, "etw_ready": True,
             "is_admin": False, "npcap_ready": True, "npcap_standard_access": True,
             "node": {"available": True, "message": "组件齐全"}}
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    monkeypatch.setattr(ctrl, "probe_packet_capture", lambda **_: probe)
    # Intercept both the UI submission and controller as a safeguard against touching a device.
    monkeypatch.setattr(ctrl, "start_task", lambda *_: (False, "offline"))
    browser = qt_browser
    assert browser.open(server["base_url"] + "/")
    wait = browser.wait_for
    wait("typeof selectedPacketEngine !== 'undefined' && !document.body.classList.contains('booting')")
    wait("byId('terminal')?.textContent.includes('本工具免费')")
    assert browser.eval_js("byId('terminal').textContent.includes('https://github.com/bluenight258/arknights-stronghold-ai/releases')")
    assert browser.eval_js("!document.querySelector('dialog[open]')")
    assert browser.eval_js("selectedPacketEngine === 'native' && byId('packetSourceRow').hidden")
    assert browser.click("#btnPerceptPacket")
    assert browser.click("#btnPktEtw")
    wait("byId('packetProbeSummary').textContent.includes('ETW 需要管理员授权')")
    assert browser.click("#btnPktNpc")
    wait("byId('packetProbeSummary').textContent.includes('普通权限')")
    assert browser.click("#btnPktEtw")
    assert browser.set_value("#inpPacketSource", "replay://offline.jsonl")
    assert browser.eval_js("!byId('packetProbeSummary').title.includes('管理员授权')")
    assert browser.click('[data-packet-engine="node"]')
    wait("byId('packetProbeBadge').textContent.includes('组件齐全')")
    wait("byId('packetProbeSummary').textContent.includes('ETW 需要管理员授权')")
    assert browser.click("#btnPktNpc")
    wait("byId('packetProbeSummary').textContent.includes('普通权限')")
    assert browser.eval_js("resolveEffectivePacketSource() === 'live://npcap'")
    probe.update(npcap_ready=False, npcap_standard_access=False)
    assert browser.click("#btnProbeRefresh")
    wait("byId('packetProbeCard').classList.contains('is-warn') && byId('packetProbeSummary').textContent.includes('未检测到 Npcap')")
    assert browser.click("#btnPktEtw")
    wait("byId('packetProbeSummary').textContent.includes('ETW 需要管理员授权')")
    assert browser.eval_js("byId('packetAdvancedFold').hidden && resolveEffectivePacketSource() === 'live://etw'")
    assert browser.eval_js("byId('packetEngineSwitch').scrollWidth <= byId('packetEngineSwitch').clientWidth")
    assert browser.open(server["base_url"] + "/")
    wait("selectedPacketEngine === 'node' && currentPerceptionMode === 'packet_fast'")
    assert browser.eval_js("document.querySelector('[data-packet-engine=node]').getAttribute('aria-pressed') === 'true'")
    browser.eval_js("""(() => {
      window.testPayloads = [];
      window.submitTask = async (_, payload) => testPayloads.push(payload);
      window.selectedBrainConfig = () => ({brain: 'rule'});
      window.validateAlphaArkStart = () => '';
      window.selectedDevice = () => ({device: 'auto'});
      void startTask();
    })()""")
    wait("testPayloads.length === 1")
    assert browser.eval_js("testPayloads[0].packet_engine === 'node' && testPayloads[0].packet_source === 'live://etw'")
    probe["node"] = {"available": False, "message": "缺少 bin/ak-cap.exe"}
    assert browser.click("#btnProbeRefresh")
    wait("byId('packetProbeSummary').textContent.includes('缺少 bin/ak-cap.exe')")
    assert browser.click('[data-packet-engine="native"]')
    assert browser.eval_js("!byId('packetAdvancedFold').hidden && resolveEffectivePacketSource() === 'replay://offline.jsonl'")
    assert browser.eval_js("!localStorage.getItem(PERCEPTION_STORAGE_KEY).includes('offline.jsonl')")
    assert browser.eval_js("!Object.hasOwn(launchSnapshot(), 'packetSource')")
    assert browser.click("#btnPktEtw")
    assert browser.eval_js("!sessionStorage.getItem(PERCEPTION_STORAGE_KEY + '_source')")
    assert browser.eval_js("resolveEffectivePacketSource() === 'live://etw'")
    assert browser.click('[data-packet-engine="node"]')
    assert browser.click("#btnPerceptOcr")
    browser.eval_js("void startTask()")
    wait("testPayloads.length === 2")
    assert browser.eval_js("testPayloads[1].packet_engine === 'native' && !testPayloads[1].packet_source")
    assert not browser.console_errors
