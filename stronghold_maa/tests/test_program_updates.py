"""Release selection and downloads use synthetic data only. Never launch an updater."""
import hashlib
import io
import json
from pathlib import Path
import stat
import sys
import threading
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import program_updates as updates


def asset(version, data=b"example", suffix="Setup-win64.exe"):
    return dict(name=f"StrongholdAI-V{version}-{suffix}", size=len(data),
                state="uploaded", digest="sha256:" + hashlib.sha256(data).hexdigest(),
                browser_download_url="https://example.invalid/not-a-download")


def release(version, *assets):
    return dict(tag_name=f"v{version}-2.8.01", draft=False, prerelease=False,
                name="程序 " + version, body="离线测试", published_at="2026-12-26T12:00:00Z",
                assets=list(assets) or [asset(version)])


def index(*rows):
    return updates.parse_releases(json.dumps(rows).encode())


def make_archive(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, data in entries:
            z.writestr(name, data)
    return stream.getvalue()


def finish(service, action, sha=""):
    payload = {"action": action}
    if sha:
        payload["sha256"] = sha
    accepted, message = service.submit(payload)
    assert accepted, message
    service.worker.join(10)
    snapshot = service.snapshot()
    assert not snapshot["busy"]
    return snapshot


def setup_service(tmp_path, monkeypatch, data=b"example", suffix="Setup-win64.exe"):
    service = updates.ProgramUpdates(tmp_path, tmp_path / "updates")
    entry = release("8.3", asset("8.3", data, suffix))
    urls = []

    def source(url):
        urls.append(url)
        return io.BytesIO(json.dumps([entry]).encode() if url == updates.RELEASES_URL else data)

    monkeypatch.setattr(updates, "_get", source)
    opened = []
    monkeypatch.setattr(updates, "_open", opened.append)
    assert not service.snapshot()["releases"] and not urls
    result = finish(service, "check")
    assert not result["failed"] and len(result["releases"]) == 1
    assert not service.download_dir.exists() and urls == [updates.RELEASES_URL]
    return service, result["releases"][0]["packages"][0]["sha256"], urls, opened


def test_beta_numbering_follows_legacy_8x_releases(monkeypatch, tmp_path):
    entries = index(*(release(v) for v in ("8.3.6.0", "0.8.37", "0.8.100", "8.3.5.4", "0.8.38")))
    assert [r["version"] for r in entries] == ["0.8.100", "0.8.38", "0.8.37", "8.3.6.0", "8.3.5.4"]
    service = updates.ProgramUpdates(tmp_path)
    monkeypatch.setattr(updates, "APP_VERSION", "0.8.37")
    monkeypatch.setattr(updates, "fetch_releases", lambda: entries)
    state = finish(service, "check")
    assert [r["direction"] for r in state["releases"]] == [1, 1, 0, -1, -1]
    assert "有新版本" in state["message"]
    monkeypatch.setattr(updates, "fetch_releases", lambda: entries[2:])
    assert "暂无更高" in finish(service, "check")["message"]
    monkeypatch.setattr(updates, "APP_VERSION", "8.3.6.0")
    assert "有新版本" in finish(service, "check")["message"]


def test_semantic_order_and_compatible_formats():
    row = release("8.3.10", asset("8.3.10"), asset("8.3.10", b"zip", "FullExperience-Portable-win64.zip"),
                  asset("8.3.10", b"demand", "OnDemand-Setup-win64.exe"),
                  asset("8.3.10", b"portable", "OnDemand-Portable-win64.zip"))
    earlier = release("8.1", {**asset("8.1"), "name": "StrongholdAI-Solo-AlphaArk-Portable-win64.zip"})
    entries = index(earlier, release("8.3.9"), row, release("8.3.2.1"))
    assert [r["version"] for r in entries] == ["8.3.10", "8.3.9", "8.3.2.1", "8.1"]
    assert [(p["edition"], p["kind"]) for p in entries[0]["packages"]] == [
        ("demand", "setup"), ("demand", "portable"), ("full", "setup"), ("full", "portable")]
    assert entries[-1]["packages"][0]["edition"] == "alphaark"
    assert "example.invalid" not in json.dumps(entries)


@pytest.mark.parametrize("bad", [
    {"name": "../unexpected.exe"}, {"name": "models_solo_v8_2801.zip"}, {"name": "SHA256SUMS"},
    {"name": "StrongholdAI-V8.3-Setup-win64.exe.sha256"}, {"name": "StrongholdAI-V8.4-Setup-win64.exe"},
    {"digest": "sha256:bad"}, {"digest": None}, {"size": True}, {"size": 0},
    {"size": updates.MAX_PAYLOAD + 1}, {"state": "starter"},
])
def test_reject_unverified_or_unrelated_artifacts(bad):
    with pytest.raises(updates.UpdateError):
        index(release("8.3", {**asset("8.3"), **bad}))


@pytest.mark.parametrize("change", [
    {"draft": True}, {"prerelease": True}, {"tag_name": "models-v8.3-2.8.01"},
    {"tag_name": "v8.3/../../file"}, {"assets": []}, {"assets": None},
    {"assets": [asset("8.3"), asset("8.3")]},
])
def test_ignore_non_program_releases(change):
    assert [r["version"] for r in index({**release("8.3"), **change}, release("8.2"))] == ["8.2"]


def test_only_server_matched_files_and_explicit_install(tmp_path, monkeypatch):
    service, sha, urls, opened = setup_service(tmp_path, monkeypatch)
    for payload in ({"action": "install", "sha256": sha}, {"action": "download", "sha256": "0"*64},
                    {"action": "download", "sha256": sha, "path": "../user.bin"},
                    {"action": "check", "url": "https://example.invalid"}, {"action": "launch"}):
        assert not service.submit(payload)[0]
    assert finish(service, "download", sha)["ready"] == sha
    assert urls[-1] == f"https://github.com/{updates.REPOSITORY}/releases/download/v8.3-2.8.01/StrongholdAI-V8.3-Setup-win64.exe"
    assert len(urls) == 2 and not opened
    assert finish(service, "download", sha)["ready"] == sha
    assert len(urls) == 2 and not opened
    path = next(service.download_dir.rglob("*.exe"))
    assert not finish(service, "install", sha)["failed"]
    assert opened == [path]
    path.write_bytes(b"changed")
    result = finish(service, "install", sha)
    assert result["failed"] and not result["ready"]
    assert not service.submit({"action": "install", "sha256": sha})[0]
    assert finish(service, "download", sha)["failed"]
    assert opened == [path] and path.read_bytes() == b"changed"


@pytest.mark.parametrize("damaged", [b"short", b"changed", b"extra bytes"])
def test_damage_never_publishes_a_partial_file(tmp_path, monkeypatch, damaged):
    service, sha, _, opened = setup_service(tmp_path, monkeypatch)
    monkeypatch.setattr(updates, "_get", lambda url: io.BytesIO(damaged))
    result = finish(service, "download", sha)
    assert result["failed"] and not result["ready"] and not opened
    assert not any(p.is_file() for p in service.download_dir.rglob("*"))
    assert not service.submit({"action": "install", "sha256": sha})[0]


def test_cancel_retry_and_failed_refresh_keep_previous_index(tmp_path, monkeypatch):
    service, sha, _, opened = setup_service(tmp_path, monkeypatch)
    waiting, go = threading.Event(), threading.Event()

    def paused(url):
        waiting.set()
        assert go.wait(5)
        return io.BytesIO(b"example")

    monkeypatch.setattr(updates, "_get", paused)
    assert service.submit({"action": "download", "sha256": sha})[0]
    try:
        assert waiting.wait(5)
        assert not service.submit({"action": "check"})[0]
        assert service.submit({"action": "cancel"})[0]
    finally:
        go.set()
        service.worker.join(10)
    assert "取消" in service.snapshot()["message"]
    assert not list(service.download_dir.rglob("*.exe"))
    assert not service.submit({"action": "cancel"})[0]
    assert finish(service, "download", sha)["ready"] == sha
    result = finish(service, "check")
    assert result["failed"] and result["releases"] and result["ready"] == sha
    assert not opened


def test_refresh_does_not_transfer_install_authorization(tmp_path, monkeypatch):
    service, sha, _, opened = setup_service(tmp_path, monkeypatch)
    assert finish(service, "download", sha)["ready"] == sha
    monkeypatch.setattr(updates, "fetch_releases", lambda: index(release("8.4")))
    assert not finish(service, "check")["ready"]
    assert not service.submit({"action": "install", "sha256": sha})[0] and not opened


def test_portable_extracts_to_fresh_directory_and_never_executes(tmp_path, monkeypatch):
    data = make_archive([("客户端/stronghold_maa/web_ui.py", b"file"), ("客户端/start.bat", b"example")])
    service, sha, _, opened = setup_service(tmp_path, monkeypatch, data, "OnDemand-Portable-win64.zip")
    assert finish(service, "download", sha)["ready"] == sha
    assert not list(service.download_dir.rglob("start.bat"))
    result = finish(service, "install", sha)
    assert not result["failed"] and result["extracted"] and not opened
    file = next(service.download_dir.rglob("start.bat"))
    file.write_bytes(b"user")
    assert finish(service, "install", sha)["failed"]
    assert file.read_bytes() == b"user" and not opened


@pytest.mark.parametrize("bad", ["../../escape", "/root", "D:/elsewhere", "file:stream", r"bad\name",
                                 "CON.txt", "a./file", "a//file", "App/STRONGHOLD_MAA/web_ui.py", "link"])
def test_portable_rejects_unsafe_entries(tmp_path, bad):
    entry = zipfile.ZipInfo(bad)
    # Windows normally converts backslashes to slashes when creating the fixture.
    entry.filename = bad
    if bad == "link":
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = tmp_path / "test.zip"
    path.write_bytes(make_archive([("app/stronghold_maa/web_ui.py", b"file"), (entry, b"x")]))
    with pytest.raises(updates.UpdateError):
        updates.unpack_portable(path, lambda: None, lambda *args: None)
    assert list(tmp_path.iterdir()) == [path]
