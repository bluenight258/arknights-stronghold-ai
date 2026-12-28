"""Automatic checks never fetch or activate weights. All responses here are synthetic."""
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import model_catalog as catalog
from agent.model_feeds import (
    COMMUNITY_DOWNLOAD_HOSTS, COMMUNITY_URL, INTERVAL, RETRY, RUNNERS_URL, ModelFeeds,
    _allowed_download_url, fetch_runners_manifest, parse_community, parse_community_installable,
    parse_runners_manifest,
)
from agent.model_library import ModelLibrary
from model_feed_fixture import community, install_demo, official


def completed(feeds):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        view = feeds.snapshot()
        if not view["checking"]:
            return view
        time.sleep(0.01)
    pytest.fail("background check did not finish")


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    lib = ModelLibrary(tmp_path)
    feeds = ModelFeeds(lib)
    feeds.automatic = True
    sources = {catalog.CATALOG_URL: official(2, "2", add=True), COMMUNITY_URL: community()}
    calls = []

    def download(url, dest, limit, report):
        calls.append((url, limit))
        data = sources[url]
        if isinstance(data, Exception):
            raise data
        dest.write_bytes(data)

    monkeypatch.setattr(catalog, "download", download)
    return feeds, sources, calls


def test_auto_catalog_changes_pin_installs_and_preserve_local_files(cloud):
    feeds, sources, calls = cloud
    lib = feeds.library
    install_demo(lib)
    sources[COMMUNITY_URL] = community(hashlib.sha256(b"demo1").hexdigest())
    assert feeds.request(automatic=True)
    view = completed(feeds)
    assert not view["errors"] and view["added"] == ["other"]
    assert sorted(calls) == sorted((url, catalog.MAX_CATALOG) for url in sources)
    assert view["community"][0]["matches"] == "demo"
    assert "file://" not in json.dumps(view)
    assert view["community"][0]["change"] == "new"
    assert INTERVAL * 1000 - 5000 <= view["next_ms"] <= INTERVAL * 1000
    assert not feeds.request(automatic=True)
    rows = {m["id"]: m for m in lib.list()["models"]}
    assert rows["demo"]["installed"] == "1" and rows["demo"]["version"] == "2"
    assert not rows["other"]["present"] and not list(lib.objects.iterdir())
    with pytest.raises(catalog.ModelError, match="重新确认"):
        lib.install("demo", expected_version="1")
    assert len(calls) == 2 and (lib.models / "demo.onnx").read_bytes() == b"demo1"
    assert not feeds.acknowledge("official", "old")
    assert feeds.acknowledge("official", view["tokens"]["official"])
    assert not ModelFeeds(lib).snapshot()["added"]
    assert lib.list()["models"][0]["installed"] == "1"


def test_metadata_rebuild_is_quiet_but_same_tag_new_hash_is_not(cloud):
    feeds, sources, _ = cloud
    assert feeds.request(automatic=True)
    first = completed(feeds)
    token = first["tokens"]["community"]
    assert feeds.acknowledge("community", token)
    sources[COMMUNITY_URL] = community(day="13", runtime_notes="edited")
    assert feeds.request(automatic=False)
    assert not completed(feeds)["community"][0]["change"]
    sources[COMMUNITY_URL] = community("b" * 64, day="14")
    assert feeds.request(automatic=False)
    latest = completed(feeds)
    assert latest["community"][0]["change"] == "changed"
    assert not feeds.acknowledge("community", token)
    assert ModelFeeds(feeds.library).snapshot()["community"] == latest["community"]
    assert feeds.acknowledge("community", latest["tokens"]["community"])
    assert not feeds.snapshot()["community"][0]["change"]


def test_preserve_valid_cache_on_partial_and_total_failure_then_recover(cloud):
    feeds, sources, _ = cloud
    assert feeds.request(automatic=True)
    first = completed(feeds)
    sources[COMMUNITY_URL] = b""
    sources[catalog.CATALOG_URL] = official(3, "3")
    assert feeds.request(automatic=False)
    partial = completed(feeds)
    assert set(partial["errors"]) == {"community"} and partial["community"] == first["community"]
    assert feeds.library.list()["sequence"] == 3
    sources.update({url: OSError("private path") for url in sources})
    assert feeds.request(automatic=False)
    offline = completed(feeds)
    assert set(offline["errors"]) == {"official", "community"}
    assert offline["checked"] == partial["checked"] and "private path" not in str(offline)
    assert RETRY * 1000 - 5000 <= offline["next_ms"] <= RETRY * 1000
    assert not feeds.request(automatic=True)
    feeds._next = 0
    sources.update({catalog.CATALOG_URL: official(4, "4"), COMMUNITY_URL: community(day="15")})
    assert feeds.request(automatic=True)
    assert not completed(feeds)["errors"] and feeds.library.list()["sequence"] == 4


def test_reject_replayed_indexes_and_in_place_replacement(cloud):
    feeds, sources, _ = cloud
    assert feeds.request(automatic=True)
    first = completed(feeds)
    sources.update({catalog.CATALOG_URL: official(), COMMUNITY_URL: community(day="10")})
    assert feeds.request(automatic=False)
    view = completed(feeds)
    assert set(view["errors"]) == {"official", "community"}
    assert all("回退" in msg for msg in view["errors"].values())
    assert first["tokens"] == view["tokens"]
    changed = json.loads(official(3, "3"))
    changed["models"]["demo"]["version"] = "2"
    sources[catalog.CATALOG_URL] = json.dumps(changed).encode()
    sources[COMMUNITY_URL] = community(day="13")
    assert feeds.request(automatic=False)
    assert "同一版本" in completed(feeds)["errors"]["official"]
    assert feeds.library.list()["sequence"] == 2


def test_slow_network_does_not_hold_writer_or_block_second_source(cloud, monkeypatch):
    feeds, _, calls = cloud
    gate = threading.Event()
    fetch = feeds._fetch

    def blocked(source):
        if source == "official":
            assert gate.wait(5)
        return fetch(source)

    monkeypatch.setattr(feeds, "_fetch", blocked)
    assert feeds.request(automatic=True)
    try:
        assert not feeds.request(automatic=False)
        deadline = time.monotonic() + 4
        while not feeds.snapshot()["community"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert feeds.snapshot()["community"] and feeds.snapshot()["checking"]
        with feeds.library.writing() as db:
            db.execute("BEGIN IMMEDIATE")
            assert not feeds.library.active(db)
    finally:
        gate.set()
    assert not completed(feeds)["errors"] and len(calls) == 2


def test_offline_opt_out_and_restricted_edition(cloud):
    feeds, _, calls = cloud
    manual = ModelFeeds(feeds.library)
    assert not manual.automatic and not manual.request(automatic=True)
    assert not calls and not feeds.library.db.exists()
    (feeds.library.root / "alphaark.only").touch()
    assert manual.request(automatic=False)
    assert not completed(manual)["community"]
    assert calls == [(catalog.CATALOG_URL, catalog.MAX_CATALOG)]


def test_corrupt_optional_cache_can_be_refreshed(cloud):
    feeds, _, _ = cloud
    assert feeds.request(automatic=True)
    completed(feeds)
    with feeds.library.connect() as db, db:
        db.execute("UPDATE model_feeds SET body=?,seen='not json' WHERE source='community'", (b"{",))
    assert "community" in feeds.snapshot()["errors"]
    assert not feeds.acknowledge("community", "stale")
    assert feeds.library.list()["sequence"] == 2
    assert feeds.request(automatic=False)
    view = completed(feeds)
    assert not view["errors"] and len(view["community"]) == 1


@pytest.mark.parametrize("raw", [
    community(name="\ud800"), community(sha=False), community(sha="bad"), community(source_repo="org/.."),
    community(source_repo="https://example.org/other"), community(files=[]),
    b"[]", b"{}", b"", b"not json", b"1" * (catalog.MAX_CATALOG + 1),
], ids=["encoding", "boolean", "hash", "repo", "url", "files", "list", "object", "empty", "json", "large"])
def test_invalid_community_data(raw):
    with pytest.raises(catalog.ModelError, match="社区清单"):
        parse_community(raw)


def test_community_respects_retirements():
    assert not parse_community(community(name="Tiny 3"))[1]
    assert not parse_community(community(pack_id="tiny_v3"))[1]


def test_parse_community_installable_marks_non_https_and_unlicensed():
    _, packs = parse_community_installable(community(sha="a" * 64))
    assert packs["sample"]["installable"] is False
    assert packs["sample"]["auto_download"] is True
    assert packs["sample"]["files"][0]["url_allowed"] is False

    https_url = "https://github.com/org/repo/releases/download/v1/weights.bin"
    assert "github.com" in COMMUNITY_DOWNLOAD_HOSTS
    _, upacks = parse_community_installable(community(
        pack_id="gfarm",
        auto_download_default=False,
        code_license="NONE",
        files=[dict(local_relpath="data/model.bin", size_bytes=12, sha256="a" * 64, url=https_url)],
    ))
    assert upacks["gfarm"]["auto_download"] is False
    assert upacks["gfarm"]["installable"] is False
    assert upacks["gfarm"]["files"][0]["url_allowed"] is True

    _, no_hash = parse_community_installable(community(
        pack_id="nohash",
        auto_download_default=True,
        code_license="MIT",
        files=[dict(local_relpath="data/model.bin", size_bytes=12, sha256="", url=https_url)],
    ))
    assert no_hash["nohash"]["auto_download"] is True
    assert no_hash["nohash"]["installable"] is False


def test_parse_runners_manifest_validates_schema_and_rejects_bad_hash():
    valid = {
        "schema": 1,
        "updated_at_utc": "2026-12-28T00:00:00Z",
        "runners": [
            {
                "runner_id": "community_cond",
                "tag": "runner-v0.3.1",
                "asset": "community_cond.zip",
                "sha256": "a" * 64,
                "size": 1024,
                "runner_exe_sha256": "B" * 64,
                "source_asset": "community_cond_src.tar.gz",
                "source_sha256": "c" * 64,
                "profiles": ["community_cond"],
            }
        ],
    }
    stamp, runners = parse_runners_manifest(json.dumps(valid).encode())
    assert stamp == "2026-12-28T00:00:00+00:00"
    assert set(runners) == {"community_cond"}
    assert runners["community_cond"]["runner_exe_sha256"] == "b" * 64

    bad_hash = json.loads(json.dumps(valid))
    bad_hash["runners"][0]["sha256"] = "bad"
    with pytest.raises(catalog.ModelError):
        parse_runners_manifest(json.dumps(bad_hash).encode())

    bad_asset = json.loads(json.dumps(valid))
    bad_asset["runners"][0]["asset"] = "../x.zip"
    with pytest.raises(catalog.ModelError):
        parse_runners_manifest(json.dumps(bad_asset).encode())

    bad_size = json.loads(json.dumps(valid))
    bad_size["runners"][0]["size"] = 0
    with pytest.raises(catalog.ModelError):
        parse_runners_manifest(json.dumps(bad_size).encode())

    missing_key = json.loads(json.dumps(valid))
    del missing_key["runners"][0]["runner_exe_sha256"]
    with pytest.raises(catalog.ModelError):
        parse_runners_manifest(json.dumps(missing_key).encode())


def test_snapshot_exposes_sanitized_community_status_and_runners_failure_is_nonfatal(cloud):
    feeds, sources, _ = cloud
    sources[COMMUNITY_URL] = community(
        pack_id="jiyideshenke_alphaark_cond_v031",
        auto_download_default=True,
        code_license="GPL-3.0-or-later",
        files=[dict(
            local_relpath="data/model",
            size_bytes=5,
            sha256="a" * 64,
            url="https://github.com/jiyideshenke/alpha-ark-cond/releases/download/econ-v0.3.1-cond/cur",
        )],
    )
    assert feeds.request(automatic=True)
    view = completed(feeds)
    assert not view["errors"]
    entry = view["community"][0]
    assert entry["status"] == "not_installed"
    assert entry["installable"] is True
    assert entry["auto_download"] is True
    assert entry["download_bytes"] == 5
    assert entry["reusable_bytes"] == 0
    assert entry["installed"] is False
    assert entry["play_mode"] in ("both", "solo", "coop", "aux")
    assert "url" not in entry
    assert "files" not in entry
    assert "file://" not in json.dumps(view)

    sources[RUNNERS_URL] = OSError("runners unavailable")
    with pytest.raises(catalog.ModelError):
        fetch_runners_manifest(feeds.library)
    after = feeds.snapshot()
    assert not after["errors"]
    assert after["community"] == view["community"]
    assert after["checked"] == view["checked"]


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/org/repo/releases/download/v1/a.bin", True),
    ("https://github.com:443/org/repo/a.bin", True),
    ("https://www.modelscope.cn/models/a/b/resolve/master/a.onnx", True),
    ("https://github.com:8443/org/repo/a.bin", False),
    ("http://github.com/org/repo/a.bin", False),
    ("https://@github.com/org/repo/a.bin", False),
    ("https://user:pass@github.com/org/repo/a.bin", False),
    ("https://github.com/org/repo/a\n.bin", False),
    ("https://github.com/org/repo/a\t.bin", False),
    ("https://raw.githubusercontent.com.evil.com/a.bin", False),
    ("file:///private/a.bin", False),
])
def test_allowed_download_url_boundaries(url, expected):
    assert _allowed_download_url(url) is expected


def test_parse_community_installable_rejects_traversal_case_collision_and_bad_md5():
    https_url = "https://github.com/org/repo/releases/download/v1/w.bin"
    raw = json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T00:00:00Z",
        "pack_count": 5,
        "packs": [
            {
                "pack_id": "traversal",
                "name": "Traversal",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "files": [{"local_relpath": "../evil.bin", "size_bytes": 5, "sha256": "a" * 64, "url": https_url}],
            },
            {
                "pack_id": "collision",
                "name": "Collision",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "files": [
                    {"local_relpath": "data/Model.bin", "size_bytes": 5, "sha256": "a" * 64, "url": https_url},
                    {"local_relpath": "data/model.bin", "size_bytes": 5, "sha256": "b" * 64, "url": https_url},
                ],
            },
            {
                "pack_id": "bad_md5",
                "name": "Bad MD5",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "files": [{"local_relpath": "data/ok.bin", "size_bytes": 5, "sha256": "a" * 64,
                           "md5": "not-md5", "url": https_url}],
            },
            {
                "pack_id": "blank_license",
                "name": "Blank License",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "   ",
                "files": [{"local_relpath": "data/ok.bin", "size_bytes": 5, "sha256": "a" * 64, "url": https_url}],
            },
            {
                "pack_id": "tiny_bad",
                "name": "Tiny Retired",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "   ",
                "files": [{"local_relpath": "data/中文 空格.bin", "size_bytes": 5, "sha256": "a" * 64,
                           "md5": "bad", "url": "x" * 3000}],
            },
        ],
    }).encode()
    _, packs = parse_community_installable(raw)
    assert "tiny_bad" not in packs
    for key in ("traversal", "collision", "bad_md5", "blank_license"):
        assert packs[key]["installable"] is False
        assert packs[key]["files"] == []


def test_snapshot_states_degradation_and_overlay_sanitization(cloud, monkeypatch):
    feeds, sources, _ = cloud
    lib = feeds.library
    install_demo(lib)
    demo_sha = hashlib.sha256(b"demo1").hexdigest()
    https_url = "https://github.com/org/repo/releases/download/v1/w.bin"
    sources[COMMUNITY_URL] = json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T00:00:00Z",
        "pack_count": 4,
        "packs": [
            {
                "pack_id": "ready_pack",
                "name": "Ready",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "files": [{"local_relpath": "data/model", "size_bytes": 5, "sha256": demo_sha, "url": https_url}],
            },
            {
                "pack_id": "unlicensed_pack",
                "name": "Unlicensed",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": False,
                "code_license": "NONE",
                "files": [{"local_relpath": "data/model", "size_bytes": 5, "sha256": "b" * 64, "url": https_url}],
            },
            {
                "pack_id": "nonstandard_rel",
                "name": "NonStandard",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "code_license": "MIT",
                "files": [{"local_relpath": "data/中文 路径.onnx", "size_bytes": 9, "sha256": "c" * 64, "url": https_url}],
            },
            {
                "pack_id": "tiny_legacy",
                "name": "Tiny Legacy",
                "source_repo": "author/project",
                "release_tag": "v1",
                "integration_mode": "onnx_maa_classify",
                "auto_download_default": True,
                "files": [{"local_relpath": "data/tiny bad.onnx", "size_bytes": 5, "sha256": "d" * 64,
                           "md5": "bad", "url": "x" * 2500}],
            },
        ],
    }).encode()
    assert feeds.request(automatic=True)
    view = completed(feeds)
    assert not view["errors"]
    by_id = {entry["id"]: entry for entry in view["community"]}
    assert set(by_id) == {"ready_pack", "unlicensed_pack", "nonstandard_rel"}
    # 接入 Task 3 真实 overlay 后，未列入原生映射的同哈希辅助包不得误标为 ready_selectable。
    assert by_id["ready_pack"]["status"] == "not_installed"
    assert by_id["ready_pack"]["matches"] == "demo"
    assert by_id["unlicensed_pack"]["status"] == "unlicensed_blocked"
    assert by_id["unlicensed_pack"]["download_bytes"] == 0
    assert by_id["nonstandard_rel"]["installable"] is False
    assert by_id["nonstandard_rel"]["download_bytes"] == 0

    # 无 overlay 时仍保留 _default_community_status 的默认回退契约。
    monkeypatch.setattr(lib, "community_status_overlay", None)
    fallback_by_id = {entry["id"]: entry for entry in feeds.snapshot()["community"]}
    assert fallback_by_id["ready_pack"]["status"] == "ready_selectable"
    assert fallback_by_id["ready_pack"]["installed"] is True
    assert fallback_by_id["ready_pack"]["selectable_profile_id"] == "demo"

    def bad_overlay(db, raw):
        return {
            "ready_pack": {
                "status": "reusable_local",
                "status_label": "可零下载复用",
                "installed": True,
                "reusable_bytes": 5,
                "download_bytes": 0,
                "selectable_profile_id": "models/demo.onnx",
                "play_mode": "solo",
                "url": "https://evil.com/leak",
                "files": [{"url": "file:///secret"}],
                "matches": "hijacked",
            },
            "unlicensed_pack": {
                "status": "not_valid_status",
                "status_label": "缓存于 /home/alice/weights",
                "installed": "yes",
                "reusable_bytes": True,
                "download_bytes": -5,
                "selectable_profile_id": "../evil",
                "play_mode": "bad_mode",
            },
            "nonstandard_rel": {
                "status_label": "C:/Users/alice/weights",
                "selectable_profile_id": "https://evil.com/p",
            },
        }

    monkeypatch.setattr(lib, "community_status_overlay", bad_overlay, raising=False)
    overlaid = feeds.snapshot()
    obby = {entry["id"]: entry for entry in overlaid["community"]}
    assert obby["ready_pack"]["status"] == "reusable_local"
    assert obby["ready_pack"]["status_label"] == "可零下载复用"
    assert obby["ready_pack"]["selectable_profile_id"] == "models/demo.onnx"
    assert obby["ready_pack"]["play_mode"] == "solo"
    assert obby["ready_pack"]["matches"] == "demo"
    assert "url" not in obby["ready_pack"] and "files" not in obby["ready_pack"]
    assert obby["unlicensed_pack"]["status"] == "unlicensed_blocked"
    assert obby["unlicensed_pack"]["installed"] is False
    assert obby["unlicensed_pack"]["reusable_bytes"] == 0
    assert obby["unlicensed_pack"]["download_bytes"] == 0
    assert obby["unlicensed_pack"]["play_mode"] == "aux"
    assert "C:/Users" not in json.dumps(overlaid)
    assert "/home/alice" not in json.dumps(overlaid)
    assert "evil.com" not in json.dumps(overlaid)
    assert "file://" not in json.dumps(overlaid)

    # 规格 6 态枚举均应通过 overlay 脱敏校验，旧非规格状态必须被过滤。
    six_states = (
        "not_installed",
        "reusable_local",
        "installed_weights_only",
        "ready_selectable",
        "unlicensed_blocked",
        "verify_failed",
    )
    for state in six_states:
        monkeypatch.setattr(
            lib,
            "community_status_overlay",
            lambda db, raw, _s=state: {"ready_pack": {"status": _s}},
            raising=False,
        )
        snap = {entry["id"]: entry for entry in feeds.snapshot()["community"]}
        assert snap["ready_pack"]["status"] == state


def test_fetch_runners_manifest_cache_hit_offline_error_and_rollback(cloud):
    feeds, sources, calls = cloud
    lib = feeds.library
    with pytest.raises(catalog.ModelError):
        fetch_runners_manifest(lib, allow_network=False)

    def make_runners(day="12"):
        return json.dumps({
            "schema": 1,
            "updated_at_utc": f"2026-12-{day}T00:00:00Z",
            "runners": [{
                "runner_id": "community_cond",
                "tag": "runner-v0.3.1",
                "asset": "community_cond.zip",
                "sha256": "a" * 64,
                "size": 1024,
                "runner_exe_sha256": "b" * 64,
                "source_asset": "community_cond_src.tar.gz",
                "source_sha256": "c" * 64,
                "profiles": ["community_cond"],
            }],
        }).encode()

    sources[RUNNERS_URL] = make_runners("12")
    got = fetch_runners_manifest(lib)
    assert "community_cond" in got and len(calls) == 1

    sources[RUNNERS_URL] = OSError("should use cache")
    cached = fetch_runners_manifest(lib)
    assert cached == got and len(calls) == 1
    assert fetch_runners_manifest(lib, allow_network=False) == got

    with lib.connect() as db, db:
        db.execute("UPDATE model_feeds SET checked=? WHERE source='runners'", (0,))
    sources[RUNNERS_URL] = make_runners("10")
    with pytest.raises(catalog.ModelError, match="回退"):
        fetch_runners_manifest(lib)
    assert fetch_runners_manifest(lib, allow_network=False) == got
