"""Exercise the real workbench and local HTTP server without contacting GitHub."""
import hashlib
import io
import json
import threading
import zipfile

from .test_workbench import workbench


def test_program_update_requests_are_local_and_cannot_choose_paths(live_server_factory, tmp_path, monkeypatch):
    service = live_server_factory(tmp_path)
    client, ctrl = service["client"], service["controller"]
    path = "/api/program-updates"
    origin = {"Origin": client.base_url}
    headers = {**origin, "X-Stronghold-Update": "1"}
    body = {"action": "check"}
    assert client.get(path).json()["releases"] == []
    assert client.get(path, headers={"Origin": "https://example.invalid"}).status_code == 403
    assert client.post(path, body, headers=origin).status_code == 403
    assert client.post(path, body, headers={"X-Stronghold-Update": "1"}).status_code == 403
    assert client.post(path, body, headers={**headers, "Origin": "https://example.invalid"}).status_code == 403
    assert client.post(path, body, headers={**headers, "Content-Type": "text/plain"}).status_code == 403
    assert client.post(path, {**body, "url": "https://example.invalid"}, headers=headers).status_code == 409
    assert client.post(path, {"action": "install", "path": "a.exe"}, headers=headers).status_code == 409
    monkeypatch.setattr(ctrl, "_attached_controller", object())
    blocked = client.post(path, {"action": "install", "sha256": "0"*64}, headers=headers)
    assert blocked.status_code == 409 and "停止实机任务" in blocked.json()["message"]
    assert ctrl.program_updates.worker is None


def test_choose_old_version_confirm_download_cancel_and_unpack(workbench, tmp_path, monkeypatch):
    page, ctrl = workbench
    from agent import program_updates as updates

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zip_file:
        zip_file.writestr("app/stronghold_maa/web_ui.py", b"synthetic")
    data = stream.getvalue()
    sha = hashlib.sha256(data).hexdigest()

    def package(name, content):
        return dict(name="StrongholdAI-V" + name, state="uploaded", size=len(content),
                    digest="sha256:" + hashlib.sha256(content).hexdigest())

    releases = [
        dict(tag_name="v8.3.4-2.8.01", draft=False, prerelease=False,
             body="<img src=x onerror=alert(1)>\n| 项目 | 说明 |\n|---|---|\n| 界面 | 修复 |",
             assets=[package("8.3.4-Setup-win64.exe", b"old"),
                     package("8.3.4-FullExperience-Portable-win64.zip", data)]),
        dict(tag_name="v9.0-2.8.02", draft=False, prerelease=False,
             assets=[package("9.0-OnDemand-Setup-win64.exe", b"new")]),
    ]
    calls, opened = [], []
    go = threading.Event()

    def source(url):
        calls.append(url)
        if url == updates.RELEASES_URL:
            return io.BytesIO(json.dumps(releases).encode())
        assert go.wait(12)
        return io.BytesIO(data)

    monkeypatch.setattr(updates, "_get", source)
    monkeypatch.setattr(updates, "_open", opened.append)
    ctrl.program_updates.download_dir = tmp_path / "downloads"
    assert page.click("#openProgramUpdates")
    page.wait_for("byId('programUpdates').open && !byId('checkProgramUpdates').disabled")
    assert not calls
    assert page.click("#checkProgramUpdates")
    page.wait_for("byId('updateVersion').options.length === 2")
    assert page.eval_js("byId('updateVersion').value === 'v9.0-2.8.02'")
    assert page.eval_js("byId('updateBadge').textContent.includes('可升级')")
    assert page.eval_js("byId('updateCompatibility').textContent.includes('游戏版本不同')")
    assert page.set_value("#updateVersion", "v8.3.4-2.8.01")
    page.wait_for("byId('updatePackage').options.length === 2")
    assert page.eval_js("byId('updateBadge').textContent.includes('历史版本')")
    assert page.eval_js("!byId('updateNotes').querySelector('img')")
    assert page.eval_js("byId('updateNotes').textContent.includes('<img') && !byId('updateNotes').textContent.includes('---')")
    assert page.set_value("#updatePackage", sha)
    assert page.click("#updateDownload")
    assert page.eval_js("!byId('updateConfirmBox').hidden && byId('updateVersion').disabled")
    assert page.click("#updateBack")
    assert len(calls) == 1 and not ctrl.program_updates.download_dir.exists()
    try:
        assert page.click("#updateDownload") and page.click("#updateConfirm")
        page.wait_for("!byId('updateCancel').hidden && !byId('updateTransfer').hidden")
        assert page.click("#updateCancel")
        page.wait_for("byId('updateMessage').textContent.includes('取消')")
    finally:
        go.set()
    page.wait_for("!byId('updateDownload').hidden && !byId('updateVersion').disabled")
    assert not list(ctrl.program_updates.download_dir.rglob("*.zip"))
    assert page.click("#updateDownload") and page.click("#updateConfirm")
    page.wait_for("!byId('updateInstall').hidden")
    assert page.eval_js("byId('updateMessage').textContent.includes('校验通过')")
    assert not list(ctrl.program_updates.download_dir.rglob("*.py"))
    assert page.click("#updateInstall") and page.click("#updateConfirm")
    page.wait_for("byId('updateMessage').textContent.includes('已解压')")
    assert list(ctrl.program_updates.download_dir.rglob("web_ui.py"))
    assert not opened and not ctrl._proc
    assert page.click("#closeProgramUpdates") and page.click("#openSettings")
    assert page.click("#settingsProgramUpdates")
    page.wait_for("byId('programUpdates').open && !byId('checkProgramUpdates').disabled")
    assert page.eval_js("byId('updatePackage').value") == sha
    assert not opened
