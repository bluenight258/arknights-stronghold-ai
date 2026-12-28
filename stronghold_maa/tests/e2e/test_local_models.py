"""Local browser-to-library flow on loopback, without device discovery or GitHub."""
import base64
import json

import pytest

from .test_workbench import workbench  # noqa: F401
from policy_fixture import policy_bytes


def _body(header, data):
    return json.dumps(header).encode() + b"\n" + data


def _post(client, action, body, **headers):
    return client.session.post(
        client.base_url + "/api/model-library/" + action, data=body, timeout=10,
        headers={"Content-Type": "application/x-stronghold-model", "Origin": client.base_url, **headers},
    )


def test_loopback_import_refuses_cross_origin_paths_and_live_tasks(live_server_factory, tmp_path):
    service = live_server_factory(tmp_path)
    client, controller = service["client"], service["controller"]
    data = policy_bytes()
    header = dict(kind="onnx", id="mine", version="1", name="试用", sizes=[len(data), 0, 0])
    body = _body(header, data)
    for headers in [
        {"Origin": None}, {"Origin": "null"}, {"Origin": "https://example.invalid"},
        {"Origin": client.base_url.replace("127.0.0.1", "localhost")},
        {"Content-Type": "text/plain"}, {"Sec-Fetch-Site": "cross-site"},
    ]:
        assert _post(client, "import", body, **headers).status_code == 403
    assert _post(client, "import", _body({**header, "path": "bad"}, data)).status_code == 400
    assert _post(client, "preview", body).status_code == 400
    assert _post(client, "import", _body({"kind": "package"}, data)).status_code == 400
    assert client.post("/api/model-library", {"action": "import", "id": "abc"}).status_code == 409
    controller._attached_controller = object()
    try:
        assert _post(client, "import", body).status_code == 409
    finally:
        controller._attached_controller = None
    (tmp_path / "alphaark.only").touch()
    assert _post(client, "import", body).status_code == 403
    assert not controller.library.db.exists()


def _select(page, filename, data):
    content = base64.b64encode(data).decode()
    page.eval_js("""(() => {
      const bytes = Uint8Array.from(atob(%s), c => c.charCodeAt(0));
      const transfer = new DataTransfer();
      transfer.items.add(new File([bytes], %s));
      const picker = byId("libraryFile");
      picker.files = transfer.files;
      picker.dispatchEvent(new Event("change"));
      return true;
    })()""" % (json.dumps(content), json.dumps(filename)))


def test_raw_onnx_and_package_import_preview_selection_and_rollback(workbench, tmp_path):
    pytest.importorskip("onnxruntime")
    from agent.model_packages import pack_onnx

    page, controller = workbench
    assert page.click(".library-open")
    page.wait_for("byId('utilityDock').open && byId('libraryNotice').textContent.length > 0")
    assert page.click("#libraryImport")
    _select(page, "test.onnx", policy_bytes())
    page.wait_for("!byId('libraryConfirm').disabled")
    assert page.eval_js("byId('librarySlug').value") == "test"
    assert page.click("#libraryConfirm")
    page.wait_for("byId('libraryRows').textContent.includes('V8')", timeout_sec=20)
    assert page.eval_js("availableModels.some(m => m.id === 'models/local_test.onnx')")
    assert page.eval_js("coopModels.some(m => m.id === 'models/local_test.onnx')")
    assert controller.library.list()["models"][0]["installed"] == "1"

    source = tmp_path / "replacement.onnx"
    source.write_bytes(policy_bytes(879, 28, 1))
    package = tmp_path / "second.shmodel"
    sha = pack_onnx(source, package, "test", "2", "新版本", "<b>测试</b>", "作者")
    assert page.click("#libraryImport")
    _select(page, "second.shmodel", package.read_bytes())
    page.wait_for("byId('libraryPreview').textContent.includes('SHA-256')")
    assert sha in page.eval_js("byId('libraryPreview').textContent")
    assert not page.eval_js("Boolean(byId('libraryPreview').querySelector('b'))")
    assert "当前版本为 1" in page.eval_js("byId('libraryTarget').textContent")
    assert controller.library.list()["models"][0]["installed"] == "1"
    assert page.click("#libraryConfirm")
    page.wait_for("byId('libraryRows').textContent.includes('V6')", timeout_sec=20)
    assert "作者" in page.eval_js("byId('libraryRows').textContent")
    assert page.click("[data-model-id='local_test'] button:nth-child(2)")
    page.wait_for("byId('libraryRows').textContent.includes('V8')", timeout_sec=20)
    assert controller.library.list()["models"][0]["installed"] == "1"
    assert page.click("[data-model-id='local_test'] button:last-child")
    page.wait_for("!byId('utilityDock').open")
    assert page.eval_js("byId('selModel').value") == "models/local_test.onnx"
    assert not controller._proc

def test_importing_coop_only_never_selects_it_for_solo(workbench):
    page, controller = workbench
    assert page.click(".library-open")
    page.wait_for("byId('libraryNotice').textContent.length > 0")
    assert page.click("#libraryImport")
    _select(page, "duo.onnx", policy_bytes())
    assert page.set_value("#libraryMode", "coop")
    assert page.click("#libraryConfirm")
    page.wait_for("byId('libraryRows').textContent.includes('联机选用')", timeout_sec=20)
    assert page.eval_js("brainZone === 'solo' && !byId('selModel').value")
    assert page.click("[data-model-id='local_duo'] button:last-child")
    page.wait_for("brainZone === 'coop' && !byId('utilityDock').open")
    assert page.eval_js("byId('selModel').value") == "models/local_duo.onnx"
    assert page.click("#btnZoneSolo")
    page.wait_for("brainZone === 'solo' && !byId('selModel').value")
    assert controller.list_available_models() == []
    assert not controller._proc

def test_empty_on_demand_workbench_routes_ai_start_to_library(workbench, monkeypatch):
    page, controller = workbench
    (controller.root_dir / "models.on-demand").touch()
    requests = []
    monkeypatch.setattr(controller, "start_task", lambda payload: (requests.append(payload) or False, "unexpected"))
    assert page.open(page.eval_js("location.href"))
    page.wait_for("connected && metadataReady && document.body.classList.contains('models-on-demand')")
    page.eval_js("currentMode = 'auto', byId('selBrain').value = 'onnx', syncControls()")
    assert page.click("#btnStart")
    page.wait_for("byId('utilityDock').open && activeDockTab === 'model'")
    assert not requests
