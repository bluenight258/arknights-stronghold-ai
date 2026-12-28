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
from urllib.parse import urlsplit

from . import model_catalog as catalog
from .model_catalog import ModelError, require

COMMUNITY_URL = f"https://raw.githubusercontent.com/{catalog.REPOSITORY}/main/community/weights_manifest.json"
RUNNERS_URL = f"https://raw.githubusercontent.com/{catalog.REPOSITORY}/main/community/runners_manifest.json"
COMMUNITY_DOWNLOAD_HOSTS = frozenset({
    "github.com",
    "raw.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "www.modelscope.cn",
})
INTERVAL = 30 * 60
RETRY = 5 * 60
_SOURCES = ("official", "community")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_MD5_RE = re.compile(r"[0-9a-fA-F]{32}")
_ALLOWED_STATUS_VALUES = frozenset({
    "not_installed",
    "ready_selectable",
    "unlicensed_blocked",
    "cached_reusable",
    "needs_runner",
    "runner_missing",
    "partial",
    "installing",
    "installed",
    "incompatible",
    "unavailable",
})
_ALLOWED_PLAY_MODES = frozenset({"both", "solo", "coop", "aux"})
_UNSAFE_TEXT_RE = re.compile(
    r"(?:https?://|file://|[a-zA-Z]:[/\\]|\\\\|^\s*/|"
    r"(?:^|[\s'\"(\[])/(?:home|Users|tmp|var|etc|opt|mnt|root|usr|bin|lib|proc|dev|srv|run)/)",
    re.I,
)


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


def _hex_hash(value, length=64):
    """校验固定长度十六进制摘要并转为小写。"""
    require(isinstance(value, str) and bool(re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value)))
    return value.lower()


def _allowed_download_url(url: str) -> bool:
    """仅放行白名单 HTTPS 域名、标准 443 端口、无凭据且无空白/控制字符的下载地址。"""
    if not isinstance(url, str) or not url or len(url) > 2048:
        return False
    if any(ord(c) <= 32 or ord(c) == 127 for c in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return (parsed.scheme == "https"
            and "@" not in parsed.netloc
            and not parsed.username and not parsed.password
            and port in (None, 443)
            and host in COMMUNITY_DOWNLOAD_HOSTS)


def _is_sanitized_text(value: str) -> bool:
    """拒收任何 URL、Windows 盘符路径、UNC 路径、控制字符或 POSIX 绝对路径。"""
    if not isinstance(value, str) or len(value) > 240:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        return False
    return not _UNSAFE_TEXT_RE.search(value)


def _sanitize_overlay_entry(extra: object) -> dict:
    """对外部状态叠加字典逐字段做强类型与脱敏白名单校验。"""
    if not isinstance(extra, dict):
        return {}
    clean = {}
    for field, val in extra.items():
        if field in ("auto_download", "installable", "installed"):
            if type(val) is bool:
                clean[field] = val
        elif field in ("reusable_bytes", "download_bytes"):
            if type(val) is int and val >= 0:
                clean[field] = val
        elif field == "status":
            if type(val) is str and val in _ALLOWED_STATUS_VALUES:
                clean[field] = val
        elif field == "play_mode":
            if type(val) is str and val in _ALLOWED_PLAY_MODES:
                clean[field] = val
        elif field == "status_label":
            if type(val) is str and len(val) <= 120 and _is_sanitized_text(val):
                clean[field] = val
        elif field == "selectable_profile_id":
            if type(val) is str and (val == "" or (
                len(val) <= 120 and catalog._safe_path(val) and _is_sanitized_text(val)
            )):
                clean[field] = val
    return clean


def _community_play_mode(pack_id: str, mode: str) -> str:
    """根据包标识与接入模式推导默认适用玩法。"""
    if pack_id in ("jayzili_siracusa_v23", "jayzili_victoria_v1"):
        return "solo"
    if pack_id in ("archettto_alphaark_v032", "jiyideshenke_alphaark_cond_v031"):
        return "both"
    if mode == "onnx_maa_classify":
        return "aux"
    return "aux"


def _default_community_status(pack_id: str, meta: dict, matches: str) -> dict:
    """计算社区条目在无额外状态叠加时的默认脱敏状态。"""
    auto_download = bool(meta["auto_download"])
    installable = bool(meta["installable"])
    size = int(meta["size"])
    play_mode = _community_play_mode(pack_id, meta["mode"])
    if matches and auto_download:
        return dict(
            auto_download=auto_download,
            installable=installable,
            status="ready_selectable",
            status_label="已安装 · 可选用",
            installed=True,
            reusable_bytes=size,
            download_bytes=0,
            selectable_profile_id=matches,
            play_mode=play_mode,
        )
    if not auto_download:
        return dict(
            auto_download=False,
            installable=False,
            status="unlicensed_blocked",
            status_label="未声明许可 · 禁止安装",
            installed=False,
            reusable_bytes=0,
            download_bytes=0,
            selectable_profile_id="",
            play_mode=play_mode,
        )
    return dict(
        auto_download=True,
        installable=installable,
        status="not_installed",
        status_label="未安装 · 可在线获取" if installable else "未安装 · 暂不支持在线获取",
        installed=False,
        reusable_bytes=0,
        download_bytes=size if installable else 0,
        selectable_profile_id="",
        play_mode=play_mode,
    )


def _parse_community_raw(raw: bytes, *, installable_mode: bool):
    """共享社区清单基础校验，按需返回脱敏摘要结构或服务端可安装结构。"""
    try:
        require(len(raw) <= catalog.MAX_CATALOG)
        obj = json.loads(raw)
        require(isinstance(obj, dict))
        require(type(obj["schema"]) is int and obj["schema"] == 1)
        items = obj["packs"]
        require(isinstance(items, list) and type(obj["pack_count"]) is int
                and len(items) == obj["pack_count"] <= 512)
        stamp = datetime.fromisoformat(_text(obj["updated_at_utc"], 40))
        require(stamp.tzinfo is not None)
        result = {}
        for item in items:
            require(isinstance(item, dict))
            key = item["pack_id"]
            require(isinstance(key, str)
                    and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", key)
                    and key not in result)
            repo = item["source_repo"]
            require(isinstance(repo, str)
                    and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{1,100}", repo)
                    and repo.split("/")[1] not in (".", ".."))
            mode = _text(item["integration_mode"], 80)
            tag = _text(item["release_tag"], 128)
            files = item["files"]
            require(isinstance(files, list) and 0 < len(files) <= 256)
            fingerprints = []
            for part in files:
                require(isinstance(part, dict))
                sha = part.get("sha256")
                if sha is None:
                    sha = ""
                require(isinstance(sha, str) and (not sha or bool(_SHA256_RE.fullmatch(sha))))
                sha_low = sha.lower()
                size = part["size_bytes"]
                require(type(size) is int and 0 <= size <= 2**46)
                rel = _text(part["local_relpath"], 512)
                fingerprints.append((rel, size, sha_low))
            name = _text(item["name"], 160)
            if "tiny" in key.lower() or "tiny" in name.lower():
                continue
            license_text = _text(item.get("weights_license") or "许可未注明", 240)
            notes_text = _text(item.get("runtime_notes") or mode, 1200)
            if not installable_mode:
                result[key] = dict(
                    id=key, name=name, repo=repo, mode=mode, version=tag,
                    license=license_text, notes=notes_text,
                    size=sum(p[1] for p in fingerprints),
                    sha=[p[2] for p in fingerprints],
                    signature=_signature([repo, mode, tag, sorted(fingerprints)]),
                )
                continue

            # 以下为可安装严格校验：单包不满足时仅降级该包，不拖垮整个清单。
            pack_valid = True
            raw_code_license = item.get("code_license")
            if raw_code_license is None or raw_code_license == "":
                code_license = ""
            elif isinstance(raw_code_license, str) and len(raw_code_license) <= 120 and raw_code_license.strip():
                try:
                    raw_code_license.encode("utf-8")
                    code_license = " ".join(raw_code_license.split())
                except UnicodeEncodeError:
                    code_license = ""
                    pack_valid = False
            else:
                code_license = ""
                pack_valid = False

            auto_download = (pack_valid
                             and item.get("auto_download_default") is True
                             and code_license.strip().upper() != "NONE")

            parsed_files = []
            relpaths = []
            for part, (rel, size, sha_low) in zip(files, fingerprints):
                relpaths.append(rel)
                if not catalog._safe_path(rel):
                    pack_valid = False
                md5 = part.get("md5")
                if md5 is None:
                    md5 = ""
                elif not isinstance(md5, str) or (md5 and not _MD5_RE.fullmatch(md5)):
                    md5 = ""
                    pack_valid = False
                else:
                    md5 = md5.lower()
                url = part.get("url")
                if url is None:
                    url = ""
                elif not isinstance(url, str) or len(url) > 2048:
                    url = ""
                    pack_valid = False
                else:
                    try:
                        url.encode("utf-8")
                    except UnicodeEncodeError:
                        url = ""
                        pack_valid = False
                parsed_files.append(dict(
                    local_relpath=rel,
                    size_bytes=size,
                    sha256=sha_low,
                    md5=md5,
                    url=url,
                    url_allowed=pack_valid and _allowed_download_url(url),
                ))

            if len(set(map(str.lower, relpaths))) != len(relpaths):
                pack_valid = False

            if not pack_valid:
                parsed_files = []

            installable = (pack_valid and auto_download and bool(parsed_files)
                           and all(bool(f["sha256"]) and f["url_allowed"] for f in parsed_files))
            result[key] = dict(
                id=key, name=name, repo=repo, mode=mode, version=tag,
                license=license_text, code_license=code_license, notes=notes_text,
                size=sum(p[1] for p in fingerprints),
                auto_download=auto_download, installable=installable,
                files=parsed_files,
            )
        return stamp.astimezone(timezone.utc).isoformat(), result
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        raise ModelError("社区清单无效或不兼容，已保留原清单") from exc


def parse_community(raw: bytes):
    """Community data is descriptive only. Never forward upstream file URLs, commands or local paths."""
    return _parse_community_raw(raw, installable_mode=False)


def parse_community_installable(raw: bytes) -> tuple[str, dict[str, dict]]:
    """供服务端安装流程解析社区权重包及白名单下载地址，禁止直接暴露给前端。"""
    return _parse_community_raw(raw, installable_mode=True)


def parse_runners_manifest(raw: bytes) -> tuple[str, dict[str, dict]]:
    """解析并强校验运行器清单（schema == 1）。"""
    try:
        require(len(raw) <= catalog.MAX_CATALOG)
        obj = json.loads(raw)
        require(isinstance(obj, dict))
        require(type(obj["schema"]) is int and obj["schema"] == 1)
        stamp = datetime.fromisoformat(_text(obj["updated_at_utc"], 40))
        require(stamp.tzinfo is not None)
        runners = obj["runners"]
        require(isinstance(runners, list) and len(runners) <= 128)
        if "runner_count" in obj:
            require(type(obj["runner_count"]) is int and obj["runner_count"] == len(runners))
        result = {}
        for item in runners:
            require(isinstance(item, dict))
            runner_id = item["runner_id"]
            require(isinstance(runner_id, str)
                    and bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", runner_id))
                    and runner_id not in result)
            tag = _text(item["tag"], 128)
            asset = _text(item["asset"], 256)
            require(catalog._safe_path(asset))
            sha256 = _hex_hash(item["sha256"])
            size = item["size"]
            require(type(size) is int and 0 < size <= catalog.MAX_MODEL)
            runner_exe_sha256 = _hex_hash(item["runner_exe_sha256"])
            source_asset = _text(item["source_asset"], 256)
            require(catalog._safe_path(source_asset))
            source_sha256 = _hex_hash(item["source_sha256"])
            profiles = item["profiles"]
            require(isinstance(profiles, (list, dict)) and 0 < len(profiles) <= 64)
            if isinstance(profiles, list):
                for entry in profiles:
                    if isinstance(entry, str):
                        _text(entry, 120)
                    else:
                        require(isinstance(entry, dict) and bool(entry))
            result[runner_id] = dict(
                runner_id=runner_id,
                tag=tag,
                asset=asset,
                sha256=sha256,
                size=size,
                runner_exe_sha256=runner_exe_sha256,
                source_asset=source_asset,
                source_sha256=source_sha256,
                profiles=profiles,
            )
        return stamp.astimezone(timezone.utc).isoformat(), result
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        raise ModelError("运行器清单无效或不兼容，已保留原清单") from exc


def fetch_runners_manifest(library, *, allow_network: bool = True) -> dict[str, dict]:
    """按需读取或刷新运行器清单缓存，单源失败不污染 official/community 状态。"""
    if library.db.exists():
        with library.connect() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_feeds'").fetchone():
                row = db.execute("SELECT checked, body FROM model_feeds WHERE source='runners'").fetchone()
                if row and type(row[0]) is int and isinstance(row[1], bytes):
                    try:
                        _, cached = parse_runners_manifest(row[1])
                        if not allow_network or int(time.time()) - row[0] < INTERVAL:
                            return cached
                    except ModelError:
                        pass
    if not allow_network:
        raise ModelError("本机尚未缓存有效的运行器清单，请先联网更新")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "runners.json"
        try:
            catalog.download(RUNNERS_URL, p, catalog.MAX_CATALOG, lambda n: None)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"运行器清单获取失败（{type(exc).__name__}），请检查网络和目录权限") from exc
        raw = p.read_bytes()
    stamp, runners = parse_runners_manifest(raw)
    with library.connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS model_feeds (source TEXT PRIMARY KEY, "
                   "checked INTEGER, body BLOB, seen TEXT)")
        prev = db.execute("SELECT body FROM model_feeds WHERE source='runners'").fetchone()
        if prev and isinstance(prev[0], bytes):
            try:
                old_stamp, _ = parse_runners_manifest(prev[0])
            except ModelError:
                old_stamp = ""
            require(stamp >= old_stamp, "运行器清单时间回退，已保留原清单")
        db.execute("INSERT OR REPLACE INTO model_feeds VALUES(?,?,?,?)",
                   ("runners", int(time.time()), raw, "{}"))
    return runners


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
                    _, installable_packs = parse_community_installable(raw)
                except ModelError:
                    result["errors"].setdefault("community", "缓存读取失败，请重新检查更新")
                    result["checked"].pop("community", None)
                    return result
                result["published"] = stamp
                result["tokens"]["community"] = _signature(signatures)
                installed = {k: set(v["files"].values()) for k, v in lib.active(db).items()
                             if not lib.protected(k) and lib.exists(k, v)}
                overlay_fn = getattr(lib, "community_status_overlay", None)
                overlay_map = overlay_fn(db, raw) if callable(overlay_fn) else None
                if not isinstance(overlay_map, dict):
                    overlay_map = {}
                for key, item in packs.items():
                    hashes = set(item.pop("sha"))
                    matches = next((k for k, known in installed.items()
                                    if "" not in hashes and hashes <= known), "")
                    item["matches"] = matches
                    changed = seen.get(key) != item.pop("signature")
                    item["change"] = ("changed" if key in seen else "new") if changed else ""
                    status_fields = _default_community_status(key, installable_packs[key], matches)
                    status_fields.update(_sanitize_overlay_entry(overlay_map.get(key)))
                    item.update(status_fields)
                    result["community"].append(item)
        return result
