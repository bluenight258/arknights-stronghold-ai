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
from agent.model_feeds import COMMUNITY_URL, INTERVAL, RETRY, ModelFeeds, parse_community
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
