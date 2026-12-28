"""Refresh two fixed GitHub indexes without installing weights or changing active models."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import tempfile
import threading
import time

from . import model_catalog as catalog
from .model_catalog import ModelError, require

COMMUNITY_URL = f"https://raw.githubusercontent.com/{catalog.REPOSITORY}/main/community/weights_manifest.json"
INTERVAL = 30 * 60
RETRY = 5 * 60
_SOURCES = ("official", "community")


def apply_catalog(library, db, raw: bytes, *, offline: bool):
    """Share the CLI's validation and rollback rules. The caller owns the transaction."""
    doc = catalog.parse_catalog(raw)
    old = library.catalog(db)
    if offline:
        require(hashlib.sha256(raw).hexdigest() in {catalog.BOOTSTRAP_SHA256, catalog.R2_SHA256} or doc == old,
                "离线目录未经本机确认，请先在线检查更新或使用内置版本")
    if old:
        require(doc["sequence"] > old["sequence"] or doc == old, "目录版本回退或序号冲突")
        for key, previous in old["models"].items():
            item = doc["models"].get(key)
            if item and previous["version"] == item["version"]:
                require(catalog.same_version_data(previous, item), "同一版本的内容发生变化，已保留原目录")
    if old != doc:
        db.execute("INSERT OR REPLACE INTO catalog VALUES(1,?)", (raw,))
    return doc


def _text(value, size):
    require(isinstance(value, str) and 0 < len(value.strip()) <= size and len(value) <= size)
    value.encode("utf-8")  # Reject unpaired surrogates before the local API encodes its response.
    return " ".join(value.split())


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse_community(raw: bytes):
    """Community data is descriptive only. Never forward upstream file URLs, commands or local paths."""
    try:
        require(len(raw) <= catalog.MAX_CATALOG)
        obj = json.loads(raw)
        require(type(obj["schema"]) is int and obj["schema"] == 1)
        items = obj["packs"]
        require(isinstance(items, list) and type(obj["pack_count"]) is int
                and len(items) == obj["pack_count"] <= 512)
        stamp = datetime.fromisoformat(_text(obj["updated_at_utc"], 40))
        require(stamp.tzinfo is not None)
        result = {}
        for item in items:
            key = item["pack_id"]
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", key) and key not in result)
            repo = item["source_repo"]
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{1,100}", repo)
                    and repo.split("/")[1] not in (".", ".."))
            mode = _text(item["integration_mode"], 80)
            tag = _text(item["release_tag"], 128)
            files = item["files"]
            require(isinstance(files, list) and 0 < len(files) <= 256)
            fingerprints = []
            for part in files:
                sha = part.get("sha256")
                if sha is None:
                    sha = ""
                require(isinstance(sha, str) and (not sha or re.fullmatch("[0-9a-fA-F]{64}", sha)))
                size = part["size_bytes"]
                require(type(size) is int and 0 <= size <= 2**46)
                fingerprints.append((_text(part["local_relpath"], 512), size, sha.lower()))
            name = _text(item["name"], 160)
            if "tiny" in key.lower() or "tiny" in name.lower():
                continue
            result[key] = dict(
                id=key, name=name, repo=repo, mode=mode, version=tag,
                license=_text(item.get("weights_license") or "许可未注明", 240),
                notes=_text(item.get("runtime_notes") or mode, 1200),
                size=sum(p[1] for p in fingerprints),
                sha=[p[2] for p in fingerprints],
                signature=_signature([repo, mode, tag, sorted(fingerprints)]),
            )
        return stamp.astimezone(timezone.utc).isoformat(), result
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        raise ModelError("社区清单无效或不兼容，已保留原清单") from exc


def _cache(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_feeds'").fetchone():
        return {}
    rows = {}
    for key, checked, raw, seen in db.execute("SELECT source, checked, body, seen FROM model_feeds"):
        if key not in _SOURCES or type(checked) is not int or not isinstance(raw, bytes):
            continue
        try:
            seen = json.loads(seen)
        except (ValueError, TypeError, RecursionError):
            seen = {}
        rows[key] = (checked, raw, seen if isinstance(seen, dict) else {})
    return rows


def _official_ids(library, doc):
    return {key: True for key in doc["models"] if not library.protected(key)} if doc else {}


def _community_state(raw):
    stamp, items = parse_community(raw)
    return stamp, items, {k: p["signature"] for k, p in items.items()}


class ModelFeeds:
    """One single-flight check per workbench, independent of the live task and model writer."""

    def __init__(self, library):
        self.library = library
        self.automatic = os.environ.get("STRONGHOLD_OFFLINE", "").lower() not in ("1", "true", "yes")
        self._lock = threading.Lock()
        self._running = set()
        self._errors = {}
        self._next = 0.0

    def request(self, *, automatic):
        with self._lock:
            if automatic and (not self.automatic or time.monotonic() < self._next):
                return False
            if self._running:
                return False
            self._errors.clear()
            self._running = set(_SOURCES if not self.library.protected("local_") else ("official",))
            targets = tuple(self._running)
        for source in targets:
            threading.Thread(target=self._check, args=(source,), name="catalog-" + source, daemon=True).start()
        return True

    def _fetch(self, source):
        url = catalog.CATALOG_URL if source == "official" else COMMUNITY_URL
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "index.json"
            catalog.download(url, p, catalog.MAX_CATALOG, lambda n: None)
            return p.read_bytes()

    def _check(self, source):
        error = ""
        try:
            raw = self._fetch(source)
            self._save(source, raw)
        except ModelError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"检查失败（{type(exc).__name__}），请检查网络和目录权限"
        finally:
            with self._lock:
                if error:
                    self._errors[source] = error
                self._running.discard(source)
                if not self._running:
                    self._next = time.monotonic() + (RETRY if self._errors else INTERVAL)

    def _save(self, source, raw):
        # Validate before creating a database. No network, activation, weight or executable
        # operations are permitted inside the short metadata transaction.
        if source == "official":
            catalog.parse_catalog(raw)
        else:
            stamp, _, _ = _community_state(raw)
        lib = self.library
        with lib.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS model_feeds (source TEXT PRIMARY KEY, "
                       "checked INTEGER, body BLOB, seen TEXT)")
            previous = _cache(db).get(source)
            seen = previous[2] if previous else {}
            if source == "official":
                old = lib.catalog(db)
                doc = apply_catalog(lib, db, raw, offline=False)
                if not previous:
                    seen = _official_ids(lib, old or doc)
                raw = b""  # Only the regular catalog table stores installable packages.
            elif previous:
                try:
                    old_stamp, _, _ = _community_state(previous[1])
                except ModelError:
                    old_stamp = ""  # A valid response can repair a damaged optional cache.
                require(stamp >= old_stamp, "社区清单时间回退，已保留原清单")
            db.execute("INSERT OR REPLACE INTO model_feeds VALUES(?,?,?,?)",
                       (source, int(time.time()), raw, json.dumps(seen)))

    def acknowledge(self, source, token):
        if source not in _SOURCES or not self.library.db.exists():
            return False
        with self.library.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            entry = _cache(db).get(source)
            if not entry:
                return False
            try:
                now = (_official_ids(self.library, self.library.catalog(db)) if source == "official"
                       else _community_state(entry[1])[2])
            except ModelError:
                return False
            if token != _signature(now):
                return False
            db.execute("UPDATE model_feeds SET seen=? WHERE source=?", (json.dumps(now), source))
            return True

    def snapshot(self):
        with self._lock:
            result = dict(checking=bool(self._running), errors=self._errors.copy(),
                          checked={}, added=[], community=[], tokens={}, automatic=self.automatic,
                          next_ms=max(0, int((self._next - time.monotonic()) * 1000)))
        lib = self.library
        if not lib.db.exists():
            return result
        with lib.connect() as db:
            cache = _cache(db)
            result["checked"] = {s: row[0] for s, row in cache.items()}
            if "official" in cache:
                current = _official_ids(lib, lib.catalog(db))
                result["added"] = sorted(current.keys() - cache["official"][2].keys())
                result["tokens"]["official"] = _signature(current)
            if "community" in cache and not lib.protected("local_"):
                _, raw, seen = cache["community"]
                try:
                    stamp, packs, signatures = _community_state(raw)
                except ModelError:
                    result["errors"].setdefault("community", "缓存读取失败，请重新检查更新")
                    result["checked"].pop("community", None)
                    return result
                result["published"] = stamp
                result["tokens"]["community"] = _signature(signatures)
                installed = {k: set(v["files"].values()) for k, v in lib.active(db).items()
                             if not lib.protected(k) and lib.exists(k, v)}
                for key, item in packs.items():
                    hashes = set(item.pop("sha"))
                    item["matches"] = next((k for k, known in installed.items()
                                            if "" not in hashes and hashes <= known), "")
                    changed = seen.get(key) != item.pop("signature")
                    item["change"] = ("changed" if key in seen else "new") if changed else ""
                    result["community"].append(item)
        return result
