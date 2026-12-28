"""社区权重包的 SQLite 安装登记、本地零重复下载复用与强校验引擎。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import stat
import tempfile
import threading
import time
import zipfile
from functools import partial

from . import model_catalog as catalog
from .model_catalog import ModelError, digest, require
from .model_feeds import apply_catalog, fetch_runners_manifest, parse_community_installable
from .model_registry import (
    COMMUNITY_NATIVE_IDS,
    COMMUNITY_SOLO_NATIVE_IDS,
    NATIVE_PROFILES,
)
from .model_store import ModelStore, _matches, _plain, _validated

COMMUNITY_NATIVE_PACK_MAP: dict[str, str] = {
    "jiyideshenke_alphaark_cond_v031": "alphaark_cond_v031",
    "jayzili_siracusa_v23": "siracusa_v23",
    "jayzili_victoria_v1": "victoria_v1",
}
ALPHAARK_COMPAT_PACK_ID = "archettto_alphaark_v032"

_HEX64_RE = re.compile(r"[a-f0-9]{64}")
_PACK_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}")
_CACHE_DIGEST_MEMO: dict[tuple[str, int, int], str] = {}
_CACHE_DIGEST_LOCK = threading.Lock()
_CACHE_DIGEST_MAX = 2048

_STATUS_LABELS = {
    "not_installed": "未安装",
    "reusable_local": "可零下载复用",
    "installed_weights_only": "权重已校验落盘",
    "ready_selectable": "已就绪",
    "unlicensed_blocked": "未声明许可 · 禁止安装",
    "verify_failed": "校验异常",
}

_INSTALL_DDL = """
    CREATE TABLE IF NOT EXISTS community_installs (
        pack_id TEXT PRIMARY KEY,
        version TEXT NOT NULL,
        body TEXT NOT NULL,
        installed_at INTEGER NOT NULL,
        verified_at INTEGER NOT NULL
    )
"""


def _silent(_message: str) -> None:
    pass


def _play_mode(pack_id: str, mode: str) -> str:
    """根据包 ID 与接入模式返回适用玩法标识。"""
    if pack_id in ("jayzili_siracusa_v23", "jayzili_victoria_v1"):
        return "solo"
    if pack_id in (ALPHAARK_COMPAT_PACK_ID, "jiyideshenke_alphaark_cond_v031"):
        return "both"
    if mode == "onnx_maa_classify":
        return "aux"
    return "aux"


def _memo_digest(path: Path) -> str:
    """仅用于状态轮询的轻量摘要缓存；安装与复验路径必须直接调用 digest()。"""
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    with _CACHE_DIGEST_LOCK:
        cached = _CACHE_DIGEST_MEMO.get(key)
    if cached is not None:
        return cached
    value = digest(path)
    with _CACHE_DIGEST_LOCK:
        if len(_CACHE_DIGEST_MEMO) >= _CACHE_DIGEST_MAX:
            _CACHE_DIGEST_MEMO.clear()
        _CACHE_DIGEST_MEMO[key] = value
    return value


def _file_digest(path: Path, *, live: bool) -> str:
    return digest(path) if live else _memo_digest(path)


def _check_chain(root: Path, *parts: str) -> tuple[Path | None, str]:
    """逐层校验路径不含符号链接或联接点，返回 (叶节点路径或 None, 状态)。"""
    cur = root
    if not _plain(cur):
        return cur, "symlink"
    if not parts:
        if not cur.exists():
            return None, "missing"
        return (cur, "present") if cur.is_dir() else (cur, "not_file")
    if not cur.exists():
        return None, "missing"
    if not cur.is_dir():
        return cur, "not_file"
    for index, part in enumerate(parts):
        cur = cur / part
        if not _plain(cur):
            return cur, "symlink"
        is_leaf = index == len(parts) - 1
        if not cur.exists():
            return None, "missing"
        if is_leaf:
            return (cur, "present") if cur.is_file() else (cur, "not_file")
        if not cur.is_dir():
            return cur, "not_file"
    return None, "missing"


def _default_cache_root(app_root: Path) -> Path:
    return app_root.parent / "stronghold_rl_ai" / "runs" / "community_models"


def _plain_default_cache(app_root: Path) -> bool:
    """校验默认兄弟缓存目录的各级子目录均不是符号链接或联接点。"""
    cur = app_root.parent
    for part in ("stronghold_rl_ai", "runs", "community_models"):
        cur = cur / part
        if not _plain(cur):
            return False
        if not cur.exists():
            return True
    return True


def community_cache_roots(app_root: Path) -> list[Path]:
    """返回经 _plain 校验且存在的本地只读社区缓存目录（去重）。"""
    candidates: list[Path] = []
    env_dir = os.environ.get("STRONGHOLD_COMMUNITY_CACHE_DIR", "").strip()
    if env_dir:
        env_path = Path(env_dir)
        if _plain(env_path) and env_path.is_dir():
            candidates.append(env_path)
    default_root = _default_cache_root(app_root)
    if _plain_default_cache(app_root) and default_root.is_dir():
        candidates.append(default_root)

    roots: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        norm = os.path.normcase(str(path.resolve()))
        if norm not in seen:
            seen.add(norm)
            roots.append(path)
    return roots


def list_community_installs(db: sqlite3.Connection) -> dict[str, dict]:
    """读取 community_installs 全部登记记录；表不存在时返回空字典。"""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='community_installs'"
    ).fetchone():
        return {}
    rows = db.execute(
        "SELECT pack_id, version, body, installed_at, verified_at FROM community_installs"
    ).fetchall()
    result: dict[str, dict] = {}
    for pack_id, version, raw_body, installed_at, verified_at in rows:
        try:
            body = json.loads(raw_body)
        except (ValueError, TypeError, RecursionError):
            body = {}
        result[pack_id] = {
            "version": version,
            "body": body if isinstance(body, dict) else {},
            "installed_at": int(installed_at),
            "verified_at": int(verified_at),
        }
    return result


def _upsert_install(
    db: sqlite3.Connection,
    pack_id: str,
    version: str,
    body: dict,
    installed_at: int,
    verified_at: int,
) -> None:
    db.execute(_INSTALL_DDL)
    db.execute(
        "INSERT INTO community_installs(pack_id, version, body, installed_at, verified_at) "
        "VALUES(?,?,?,?,?) "
        "ON CONFLICT(pack_id) DO UPDATE SET "
        "version=excluded.version, body=excluded.body, "
        "installed_at=excluded.installed_at, verified_at=excluded.verified_at",
        (pack_id, version, json.dumps(body, ensure_ascii=False), int(installed_at), int(verified_at)),
    )


def _touch_verified(db: sqlite3.Connection, pack_id: str, verified_at: int) -> None:
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='community_installs'"
    ).fetchone():
        db.execute(
            "UPDATE community_installs SET verified_at=? WHERE pack_id=?",
            (int(verified_at), pack_id),
        )


def _native_key_for(pack_id: str) -> str:
    if pack_id == ALPHAARK_COMPAT_PACK_ID:
        return "alphaark"
    return COMMUNITY_NATIVE_PACK_MAP.get(pack_id, "")


def _matches_native_active(
    store: ModelStore,
    active_map: dict[str, dict],
    pack_id: str,
    pack: dict,
    *,
    live: bool,
) -> str:
    """检查对应原生配置是否已激活且所有包内文件哈希均在磁盘上实时/缓存匹配。"""
    native_key = _native_key_for(pack_id)
    if not native_key or store.protected(native_key):
        return ""
    item = active_map.get(native_key)
    if not item or not pack["files"]:
        return ""
    needed = {f["sha256"] for f in pack["files"]}
    if not needed or not all(_HEX64_RE.fullmatch(sha) for sha in needed):
        return ""
    sha_to_paths: dict[str, list[str]] = {}
    for rel, sha in item["files"].items():
        if sha in needed:
            sha_to_paths.setdefault(sha, []).append(rel)
    if set(sha_to_paths) != needed:
        return ""
    try:
        for sha, rels in sha_to_paths.items():
            matched = False
            for rel in rels:
                if not catalog._safe_path(rel):
                    continue
                leaf, state = _check_chain(store.models, *rel.split("/"))
                if state == "present" and leaf is not None and _file_digest(leaf, live=live) == sha:
                    matched = True
                    break
            if not matched:
                return ""
    except OSError:
        return ""
    return native_key


def _object_matches(store: ModelStore, sha: str, *, live: bool) -> int | None:
    """校验 objects/<sha> 存在且为普通文件且摘要匹配，成功返回实际字节数，否则返回 None。"""
    if not _HEX64_RE.fullmatch(sha):
        return None
    path = store.objects / sha
    try:
        if not _plain(path) or not path.is_file():
            return None
        file_size = path.stat().st_size
        if file_size > catalog.MAX_PART:
            return None
        if _file_digest(path, live=live) != sha:
            return None
        return file_size
    except OSError:
        return None


def _find_reusable_cache_file(
    roots: list[Path],
    pack_id: str,
    entry: dict,
    *,
    live: bool,
    strict: bool,
) -> tuple[Path, int] | None:
    """在本地只读缓存目录按 <pack_id>/<local_relpath> 查找并以 SHA-256 强校验文件。

    注意：上游社区清单的 size_bytes 存在少量估算偏差（实际 SHA-256 精确一致），
    因此此处以文件大小上限 MAX_PART + 64 位 SHA-256 为唯一完整性判据，返回 (路径, 实际字节数)。
    """
    rel = entry["local_relpath"]
    sha = entry["sha256"]
    if not catalog._safe_path(rel):
        if strict:
            raise ModelError("社区文件路径无效，已拒绝复用")
        return None
    parts = (pack_id, *rel.split("/"))
    for root in roots:
        try:
            leaf, state = _check_chain(root, *parts)
        except OSError:
            if strict:
                raise ModelError("无法读取本地社区缓存，已拒绝复用")
            continue
        if state == "missing":
            continue
        if state == "symlink":
            if strict:
                raise ModelError("本地社区缓存包含符号链接或联接点，已拒绝复用")
            continue
        if state != "present" or leaf is None:
            if strict:
                raise ModelError("本地社区缓存文件类型异常，已拒绝复用")
            continue
        try:
            file_size = leaf.stat().st_size
            if file_size > catalog.MAX_PART:
                if strict:
                    raise ModelError("本地社区缓存文件超出大小上限，已拒绝复用")
                continue
            if _file_digest(leaf, live=live) != sha:
                if strict:
                    raise ModelError("本地社区缓存文件 SHA-256 校验失败，已拒绝复用")
                continue
            return leaf, file_size
        except OSError:
            if strict:
                raise ModelError("无法读取本地社区缓存文件，已拒绝复用")
            continue
    return None


def _verify_staged_tree(
    base: Path,
    files: list[dict],
    *,
    live: bool,
) -> bool:
    """校验 community/<pack_id>/ 下全部文件无符号链接、未超限且 SHA-256 完全一致。"""
    try:
        if not _plain(base) or not base.is_dir():
            return False
        for entry in files:
            rel = entry["local_relpath"]
            sha = entry["sha256"]
            if not catalog._safe_path(rel) or not _HEX64_RE.fullmatch(sha):
                return False
            leaf, state = _check_chain(base, *rel.split("/"))
            if state != "present" or leaf is None:
                return False
            if leaf.stat().st_size > catalog.MAX_PART:
                return False
            if _file_digest(leaf, live=live) != sha:
                return False
        return True
    except OSError:
        return False


def _verify_onnx_files(base: Path, files: list[dict]) -> list[dict]:
    """以字节流模式通过 onnxruntime CPU 会话验证包内全部 .onnx 文件并采集输入输出形状。"""
    onnx_entries = [f for f in files if f["local_relpath"].lower().endswith(".onnx")]
    require(bool(onnx_entries), "ONNX 视觉模型包缺少 .onnx 文件")
    import onnxruntime as ort

    results: list[dict] = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    for entry in onnx_entries:
        rel = entry["local_relpath"]
        leaf, state = _check_chain(base, *rel.split("/"))
        require(state == "present" and leaf is not None, "ONNX 视觉模型文件缺失或包含链接")
        require(leaf.stat().st_size <= catalog.MAX_PART, "ONNX 视觉模型文件超出大小上限")
        try:
            session = ort.InferenceSession(
                leaf.read_bytes(),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            inputs = [
                {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
                for inp in session.get_inputs()
            ]
            outputs = [
                {"name": out.name, "shape": list(out.shape), "type": out.type}
                for out in session.get_outputs()
            ]
        except Exception as exc:
            raise ModelError(f"ONNX 视觉模型 CPU 校验失败（{type(exc).__name__}）") from exc
        results.append({"file": rel, "inputs": inputs, "outputs": outputs})
    return results


def _remove_path(path: Path) -> None:
    """安全删除文件、符号链接或目录，避免对非目录调用 shutil.rmtree 触发 NotADirectoryError。"""
    if not _plain(path):
        path.unlink(missing_ok=True)
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _copy_verified_to_path(src: Path, dest: Path, sha: str) -> None:
    """复制源文件到目标路径并在写入后强制校验大小上限与实时 SHA-256。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    require(dest.stat().st_size <= catalog.MAX_PART, "社区模型文件超出大小上限")
    require(digest(dest) == sha, "社区模型文件 SHA-256 校验失败")


def _build_install_body(
    pack: dict,
    *,
    target: str,
    selectable_profile_id: str,
    onnx_info: list[dict],
) -> dict:
    """生成不含任何 URL 或本地绝对路径的 SQLite 安装元数据。"""
    return {
        "name": pack["name"],
        "repo": pack["repo"],
        "mode": pack["mode"],
        "play_mode": _play_mode(pack["id"], pack["mode"]),
        "target": target,
        "selectable_profile_id": selectable_profile_id,
        "files": {f["local_relpath"]: f["sha256"] for f in pack["files"]},
        "onnx": onnx_info,
    }


def _status_dict(
    *,
    auto_download: bool,
    installable: bool,
    status: str,
    installed: bool,
    reusable_bytes: int,
    download_bytes: int,
    selectable_profile_id: str,
    play_mode: str,
) -> dict:
    return {
        "auto_download": bool(auto_download),
        "installable": bool(installable),
        "status": status,
        "status_label": _STATUS_LABELS[status],
        "installed": bool(installed),
        "reusable_bytes": int(max(0, reusable_bytes)),
        "download_bytes": int(max(0, download_bytes)),
        "selectable_profile_id": selectable_profile_id,
        "play_mode": play_mode,
    }


def inspect_community_packs(store: ModelStore, db: sqlite3.Connection, raw: bytes) -> dict[str, dict]:
    """计算全部社区包脱敏状态字段，不泄露任何本地路径或下载地址。"""
    _, packs = parse_community_installable(raw)
    installs = list_community_installs(db)
    active_map = store.active(db) if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='versions'"
    ).fetchone() and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='active'"
    ).fetchone() else {}
    roots = community_cache_roots(store.root)
    community_home = store.home / "community"

    result: dict[str, dict] = {}
    for pack_id, pack in packs.items():
        files = pack["files"]
        auto_download = bool(pack["auto_download"])
        total_bytes = int(pack["size"])
        play_mode = _play_mode(pack_id, pack["mode"])

        if not auto_download:
            result[pack_id] = _status_dict(
                auto_download=False,
                installable=False,
                status="unlicensed_blocked",
                installed=False,
                reusable_bytes=0,
                download_bytes=0,
                selectable_profile_id="",
                play_mode=play_mode,
            )
            continue

        all_valid_sha = bool(files) and all(
            bool(_HEX64_RE.fullmatch(f["sha256"])) and catalog._safe_path(f["local_relpath"])
            for f in files
        )
        reusable_bytes = 0
        missing_bytes = 0
        all_local = all_valid_sha
        can_obtain_all = all_valid_sha
        if all_valid_sha:
            for entry in files:
                sha = entry["sha256"]
                est_size = entry["size_bytes"]
                hit_size = _object_matches(store, sha, live=False)
                if hit_size is None:
                    cached = _find_reusable_cache_file(roots, pack_id, entry, live=False, strict=False)
                    hit_size = cached[1] if cached is not None else None
                if hit_size is not None:
                    reusable_bytes += hit_size
                else:
                    all_local = False
                    missing_bytes += est_size
                    if not entry["url_allowed"]:
                        can_obtain_all = False

        installable = bool(auto_download and can_obtain_all)
        native_profile = _matches_native_active(store, active_map, pack_id, pack, live=False)
        if native_profile and (
            native_profile not in COMMUNITY_NATIVE_IDS
            or store.exists(native_profile, active_map[native_profile])
        ):
            result[pack_id] = _status_dict(
                auto_download=True,
                installable=True,
                status="ready_selectable",
                installed=True,
                reusable_bytes=reusable_bytes if all_local else total_bytes,
                download_bytes=0,
                selectable_profile_id=native_profile,
                play_mode=play_mode,
            )
            continue

        if pack_id in installs:
            row = installs[pack_id]
            target_kind = str(row["body"].get("target", ""))
            if target_kind.startswith("native:"):
                ok = False
            elif not all_valid_sha or not _plain(store.home) or not _plain(community_home):
                ok = False
            else:
                ok = _verify_staged_tree(community_home / pack_id, files, live=False)
            if ok:
                result[pack_id] = _status_dict(
                    auto_download=True,
                    installable=True,
                    status="installed_weights_only",
                    installed=True,
                    reusable_bytes=reusable_bytes if all_local else total_bytes,
                    download_bytes=0,
                    selectable_profile_id="",
                    play_mode=play_mode,
                )
            else:
                result[pack_id] = _status_dict(
                    auto_download=True,
                    installable=installable,
                    status="verify_failed",
                    installed=False,
                    reusable_bytes=reusable_bytes,
                    download_bytes=missing_bytes if installable else 0,
                    selectable_profile_id="",
                    play_mode=play_mode,
                )
            continue

        if all_local:
            result[pack_id] = _status_dict(
                auto_download=True,
                installable=True,
                status="reusable_local",
                installed=False,
                reusable_bytes=reusable_bytes,
                download_bytes=0,
                selectable_profile_id="",
                play_mode=play_mode,
            )
        else:
            result[pack_id] = _status_dict(
                auto_download=True,
                installable=installable,
                status="not_installed",
                installed=False,
                reusable_bytes=reusable_bytes,
                download_bytes=missing_bytes if installable else 0,
                selectable_profile_id="",
                play_mode=play_mode,
            )
    return result


def install_community_pack(
    store: ModelStore,
    db: sqlite3.Connection,
    raw: bytes,
    pack_id: str,
    *,
    report=_silent,
    native_installer=None,
) -> str:
    """按 objects -> 本地缓存 -> 白名单 HTTPS 顺序准备权重并原子登记至 SQLite。"""
    require(not store.protected("local_"), "此精简版只支持原版 AlphaArk")
    require(isinstance(pack_id, str) and bool(_PACK_ID_RE.fullmatch(pack_id)), "社区模型包 ID 无效")
    _, packs = parse_community_installable(raw)
    pack = packs.get(pack_id)
    require(pack is not None, "社区清单中未找到此模型包")
    require(pack["auto_download"], "未声明许可证，禁止安装")
    files = pack["files"]
    require(bool(files), "社区模型包元数据无效或包含不安全路径")
    total_size = int(pack["size"])
    require(total_size <= catalog.MAX_MODEL, "社区模型包总大小超出上限")
    for entry in files:
        require(catalog._safe_path(entry["local_relpath"]), "社区模型文件路径无效")
        require(bool(_HEX64_RE.fullmatch(entry["sha256"])), "社区模型文件缺少有效的 64 位 SHA-256 摘要")
        require(entry["size_bytes"] <= catalog.MAX_PART, "社区模型单文件大小超出上限")

    require(_plain(store.home) and _plain(store.objects), "模型库目录不能是符号链接或联接点")
    store.objects.mkdir(parents=True, exist_ok=True)

    # 若原版 AlphaArk 已在本机激活且所有哈希实时一致，则零重复写盘直接登记。
    if pack_id == ALPHAARK_COMPAT_PACK_ID:
        active_map = store.active(db)
        if _matches_native_active(store, active_map, pack_id, pack, live=True) == "alphaark":
            now = int(time.time())
            body = _build_install_body(
                pack,
                target="native:alphaark",
                selectable_profile_id="alphaark",
                onnx_info=[],
            )
            with db:
                _upsert_install(db, pack_id, active_map["alphaark"]["version"], body, now, now)
            return f"{pack['name']} 已复用本机激活的原版 AlphaArk"

    # 若显式配置的外部缓存根目录本身为符号链接/联接点，直接拒绝以免静默降级到联网。
    env_dir = os.environ.get("STRONGHOLD_COMMUNITY_CACHE_DIR", "").strip()
    if env_dir:
        require(_plain(Path(env_dir)), "本地社区缓存目录包含符号链接或联接点，已拒绝复用")
    roots = community_cache_roots(store.root)

    with tempfile.TemporaryDirectory(dir=store.home) as tmp:
        tmp_root = Path(tmp)
        stage_pack = tmp_root / "pack"
        stage_pack.mkdir()
        tmp_objects = tmp_root / "objects"
        tmp_objects.mkdir()
        new_objects: dict[str, Path] = {}
        actual_total = 0

        # 第 1 阶段：全部文件校验并暂存到临时目录；任一失败均不污染 objects/ 与 SQLite。
        for index, entry in enumerate(files, 1):
            rel = entry["local_relpath"]
            sha = entry["sha256"]
            size_bytes = entry["size_bytes"]
            staged = stage_pack / rel
            label = f"校验社区文件 {index}/{len(files)}"
            report(label)

            if _object_matches(store, sha, live=True) is not None:
                _copy_verified_to_path(store.objects / sha, staged, sha)
                actual_total += staged.stat().st_size
                require(actual_total <= catalog.MAX_MODEL, "社区模型包实际总大小超出上限")
                continue

            cached = _find_reusable_cache_file(roots, pack_id, entry, live=True, strict=True)
            if cached is not None:
                _copy_verified_to_path(cached[0], staged, sha)
                actual_total += staged.stat().st_size
                require(actual_total <= catalog.MAX_MODEL, "社区模型包实际总大小超出上限")
                if sha not in new_objects:
                    obj_copy = tmp_objects / sha
                    _copy_verified_to_path(staged, obj_copy, sha)
                    new_objects[sha] = obj_copy
                continue

            require(entry["url_allowed"], "本地未命中且下载地址不受信任，禁止下载")
            # 清单 size_bytes 存在估算偏差，下载上限放宽至 max(2×估算, 估算+1 MiB) 且受 MAX_PART 封顶，
            # 最终仍以 64 位 SHA-256 精确校验为准。
            limit = (
                min(catalog.MAX_PART, max(size_bytes * 2, size_bytes + 1024 * 1024))
                if size_bytes > 0
                else catalog.MAX_PART
            )
            dl_path = tmp_root / f"dl-{index}-{sha}"
            report(f"下载社区文件 {index}/{len(files)}")
            catalog.download_community(
                entry["url"],
                dl_path,
                limit,
                lambda done, _label=label, _size=max(1, size_bytes or limit): report(
                    f"{_label} · {min(100, done * 100 // _size)}%"
                ),
            )
            require(dl_path.is_file(), "下载结果缺失")
            require(dl_path.stat().st_size <= catalog.MAX_PART, "下载文件超出大小上限")
            require(digest(dl_path) == sha, "下载文件 SHA-256 校验失败")
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dl_path, staged)
            require(digest(staged) == sha, "暂存文件 SHA-256 校验失败")
            actual_total += staged.stat().st_size
            require(actual_total <= catalog.MAX_MODEL, "社区模型包实际总大小超出上限")
            if sha not in new_objects:
                new_objects[sha] = dl_path

        # 落入 objects/ 前复核实际累计总大小与目标目录形态，避免失败时污染对象缓存。
        require(actual_total <= catalog.MAX_MODEL, "社区模型包实际总大小超出上限")
        delegated_native = native_installer is not None and (
            pack_id in COMMUNITY_NATIVE_PACK_MAP or pack_id == ALPHAARK_COMPAT_PACK_ID
        )
        community_root = store.home / "community"
        target = community_root / pack_id
        if not delegated_native:
            require(_plain(community_root), "社区模型目录不能是符号链接或联接点")
            require(not community_root.exists() or community_root.is_dir(), "社区模型目录路径不是目录，已取消操作")
            require(_plain(target), "社区模型目标目录包含符号链接，已取消操作")
            require(not target.exists() or target.is_dir(), "社区模型目标路径不是目录，已取消操作")

        # 第 2 阶段：ONNX 视觉包在写入 objects/ 与登记前先通过真实 CPU 会话加载验证。
        onnx_info = _verify_onnx_files(stage_pack, files) if pack["mode"] == "onnx_maa_classify" else []

        # 第 3 阶段：全部文件均已验证通过，原子写入 objects/。
        for sha, candidate in new_objects.items():
            dest_obj = store.objects / sha
            require(_plain(dest_obj), "模型对象缓存包含符号链接，已取消操作")
            candidate.replace(dest_obj)

        # 第 4 阶段：原生拼装委托或原子铺盘到 model_library/community/<pack_id>/。
        if delegated_native:
            return native_installer(store, db, pack, report)

        community_root.mkdir(parents=True, exist_ok=True)
        require(_plain(target), "社区模型目标目录包含符号链接，已取消操作")
        require(not target.exists() or target.is_dir(), "社区模型目标路径不是目录，已取消操作")

        backup: Path | None = None
        if target.exists():
            backup = community_root / f".bak-{pack_id}-{secrets.token_hex(6)}"
            target.rename(backup)
        try:
            stage_pack.rename(target)
        except BaseException:
            if backup is not None and backup.exists() and not target.exists():
                backup.rename(target)
            raise

        now = int(time.time())
        body = _build_install_body(
            pack,
            target="community_weights",
            selectable_profile_id="",
            onnx_info=onnx_info,
        )
        try:
            with db:
                _upsert_install(db, pack_id, pack["version"], body, now, now)
        except BaseException:
            if target.exists() or not _plain(target):
                _remove_path(target)
            if backup is not None and backup.exists():
                backup.rename(target)
            raise
        if backup is not None and (backup.exists() or not _plain(backup)):
            _remove_path(backup)

    return f"{pack['name']} 已校验并落盘（共 {len(files)} 个文件）"


def verify_community_pack(
    store: ModelStore,
    db: sqlite3.Connection,
    raw: bytes,
    pack_id: str,
    *,
    native_verifier=None,
) -> str:
    """对已安装的社区权重包执行实时 SHA-256 与符号链接复验并更新 verified_at。"""
    require(not store.protected("local_"), "此精简版只支持原版 AlphaArk")
    require(isinstance(pack_id, str) and bool(_PACK_ID_RE.fullmatch(pack_id)), "社区模型包 ID 无效")
    _, packs = parse_community_installable(raw)
    pack = packs.get(pack_id)
    require(pack is not None, "社区清单中未找到此模型包")
    files = pack["files"]
    require(bool(files), "社区模型包元数据无效或包含不安全路径")

    installs = list_community_installs(db)
    active_map = store.active(db)
    native_profile = _matches_native_active(store, active_map, pack_id, pack, live=True)
    now = int(time.time())

    if native_profile:
        message = ""
        if native_verifier is not None:
            message = native_verifier(store, db, pack) or ""
        if pack_id in installs:
            with db:
                _touch_verified(db, pack_id, now)
        return message or f"{pack['name']} 校验通过（复用已激活原生模型 {native_profile}）"

    require(pack_id in installs, "此社区模型尚未安装")
    row = installs[pack_id]
    target_kind = str(row["body"].get("target", ""))
    require(not target_kind.startswith("native:"), "关联的原生模型缺失或已变更，请重新校验安装")

    community_root = store.home / "community"
    require(_plain(store.home) and _plain(community_root), "社区模型目录不能是符号链接或联接点")
    target = community_root / pack_id
    require(_plain(target) and target.is_dir(), "社区模型目录缺失或包含符号链接")
    require(_verify_staged_tree(target, files, live=True), "社区模型文件缺失、包含链接或 SHA-256 校验失败")
    if pack["mode"] == "onnx_maa_classify":
        _verify_onnx_files(target, files)
    with db:
        _touch_verified(db, pack_id, now)
    return f"{pack['name']} 校验通过（共 {len(files)} 个文件）"


def _derive_native_version(release_tag: str, primary_weight_sha: str) -> str:
    """生成满足 _VERSION 正则的派生版本号 <release_tag>-<sha8>。"""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(release_tag or "v1").strip()).strip(".-_")
    if not slug or not slug[0].isalnum():
        slug = "v1"
    suffix = primary_weight_sha[:8].lower()
    prefix_max = 64 - 1 - len(suffix)
    prefix = slug[:prefix_max].rstrip(".-_") or "v1"
    version = f"{prefix}-{suffix}"
    require(bool(catalog._VERSION.fullmatch(version)), "生成的社区原生模型版本号无效")
    return version


def _native_description(profile_id: str, pack: dict) -> str:
    """返回社区原生模型的简体中文描述（含 victoria_v1 模拟器评测提醒）。"""
    if profile_id == "alphaark_cond_v031":
        return "社区通用条件经济模型（3000 条件单网络，econ-v0.3.1-cond）+ 原版摆位 v0.2.0 与评分 v0.1.0，支持单人与联机。"
    if profile_id == "siracusa_v23":
        return "社区叙拉古 V23 双网（ops15_env，含铃兰主动技头），仅支持单人规程 20。"
    if profile_id == "victoria_v1":
        return "社区维多利亚 V1 双网（变形者集群 + 单自选莫菲丝），仅支持单人规程 20。原作者仅完成模拟器评测，实机运行请留意观察。"
    return str(pack.get("notes") or pack.get("name") or profile_id)[:400]


def _ensure_official_catalog(store: ModelStore, db: sqlite3.Connection) -> dict:
    """优先复用本机正式目录；若干净按需版尚未同步，则拉取并验证正式目录。"""
    doc = store.catalog(db)
    if doc is not None:
        return doc
    with tempfile.TemporaryDirectory(dir=store.home) as tmp:
        cat_path = Path(tmp) / "catalog.json"
        catalog.download(catalog.CATALOG_URL, cat_path, catalog.MAX_CATALOG, lambda _n: None)
        require(cat_path.is_file() and cat_path.stat().st_size <= catalog.MAX_CATALOG, "正式目录文件无效")
        raw = cat_path.read_bytes()
    with db:
        db.execute("BEGIN IMMEDIATE")
        return apply_catalog(store, db, raw, offline=False)


def _download_missing_parts(
    store: ModelStore,
    doc: dict,
    needed_shas: set[str],
    report,
) -> None:
    """仅下载并解包尚未缓存在 objects/ 中的正式目录组件 zip。"""
    cached = {sha for sha in needed_shas if store.cached(sha)}
    missing = needed_shas - cached
    if not missing:
        return
    parts = {
        name: part
        for name, part in doc["parts"].items()
        if any(sha in missing for sha, _size in part["entries"].values())
    }
    covered = {
        sha
        for part in parts.values()
        for sha, _size in part["entries"].values()
    }
    require(missing <= covered, "正式目录缺少所需的共享数据组件")
    total = sum(part["size"] for part in parts.values())
    done = 0
    for idx, (asset, part) in enumerate(parts.items(), 1):
        with tempfile.TemporaryDirectory(dir=store.home) as tmp:
            folder = Path(tmp)
            label = f"共享组件 {idx}/{len(parts)}"
            report(label)
            zpath = folder / asset
            catalog.download(
                catalog.asset_url(asset, part),
                zpath,
                part["size"],
                lambda n, _label=label, _done=done, _total=max(1, total): report(
                    f"{_label} · {min(100, (_done + n) * 100 // _total)}%"
                ),
            )
            catalog.unpack(zpath, part, store.objects, folder)
            done += part["size"]


def _is_shared_rel(rel: str, *, need_placement_v020: bool) -> bool:
    """筛选可安全复用的 2.8.01 共享数据、评分器与许可证文件（绝不引入旧运行器或旧经济权重）。"""
    if rel in ("tables_v3_1_1.json", "diy_v3_1_1.json", "placement-scorer-v0.1.0.bin", "LICENSE", "NOTICE.md"):
        return True
    if need_placement_v020 and rel == "placement-v0.2.0.genrs":
        return True
    return rel.startswith("data/") or rel.startswith("training/")


def _collect_shared_base_files(
    store: ModelStore,
    db: sqlite3.Connection,
    *,
    need_placement_v020: bool,
    report,
) -> dict[str, tuple[Path, str]]:
    """收集 2.8.01 共享数据与评分器映射 {relpath: (source_path, sha256)}。"""
    from .alphaark_community import REQUIRED_SHARED_FILES
    from .alphaark_runtime import WEIGHTS

    fixed_scorer_sha = WEIGHTS["placement-scorer-v0.1.0.bin"]
    required = set(REQUIRED_SHARED_FILES)
    if need_placement_v020:
        required.add("placement-v0.2.0.genrs")

    # 优先零下载只读复用本机已有的完整且清单校验通过的原生目录，绝不修改原目录。
    scan_keys = ["alphaark", *(k for k in catalog.RUNNERS if k != "alphaark")]
    for key in scan_keys:
        base_dir = store.models / key
        try:
            if not _plain(base_dir) or not base_dir.is_dir():
                continue
            man_leaf, man_state = _check_chain(base_dir, "manifest.json")
            if man_state != "present" or man_leaf is None:
                continue
            meta = json.loads(man_leaf.read_bytes())
            man_hashes = meta.get("sha256") if isinstance(meta, dict) else None
            if not isinstance(man_hashes, dict) or not man_hashes:
                continue
            if man_hashes.get("placement-scorer-v0.1.0.bin") != fixed_scorer_sha:
                continue

            found: dict[str, tuple[Path, str]] = {}
            ok = True
            for rel in sorted(required):
                expected_sha = man_hashes.get(rel)
                if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha):
                    ok = False
                    break
                leaf, state = _check_chain(base_dir, *rel.split("/"))
                if state != "present" or leaf is None:
                    ok = False
                    break
                actual_sha = digest(leaf)
                if actual_sha != expected_sha:
                    ok = False
                    break
                if rel == "placement-scorer-v0.1.0.bin" and actual_sha != fixed_scorer_sha:
                    ok = False
                    break
                found[rel] = (leaf, actual_sha)
            if not ok:
                continue

            # 仅收录清单显式声明且逐级无链接、哈希完全匹配的 training/ 与许可证文件。
            for rel, expected_sha in sorted(man_hashes.items()):
                if rel in found:
                    continue
                is_training = rel.startswith("training/") and Path(rel).suffix.lower() in {".json", ".md"}
                is_notice = rel in ("LICENSE", "NOTICE.md")
                if not (is_training or is_notice):
                    continue
                if (
                    not catalog._safe_path(rel)
                    or not isinstance(expected_sha, str)
                    or not _HEX64_RE.fullmatch(expected_sha)
                ):
                    ok = False
                    break
                leaf, state = _check_chain(base_dir, *rel.split("/"))
                if state != "present" or leaf is None:
                    ok = False
                    break
                actual_sha = digest(leaf)
                if actual_sha != expected_sha:
                    ok = False
                    break
                found[rel] = (leaf, actual_sha)
            if not ok:
                continue
            return found
        except (OSError, ValueError, TypeError, RecursionError):
            continue

    # 干净按需版：从正式目录拉取共享数据/评分器压缩包落入 objects/（跳过不相关的旧运行器包）。
    doc = _ensure_official_catalog(store, db)
    require("alphaark" in doc["models"], "正式目录缺少共享基础数据，无法拼装社区原生模型")
    alpha_files = doc["models"]["alphaark"]["files"]
    selected: dict[str, str] = {}
    for full_rel, sha in alpha_files.items():
        if not full_rel.startswith("alphaark/"):
            continue
        rel = full_rel[len("alphaark/"):]
        if _is_shared_rel(rel, need_placement_v020=need_placement_v020):
            selected[rel] = sha
    missing_req = required - set(selected)
    require(not missing_req, f"正式目录缺少必需共享文件：{', '.join(sorted(missing_req)[:4])}")
    require(
        selected.get("placement-scorer-v0.1.0.bin") == fixed_scorer_sha,
        "正式目录中的摆位评分器未通过信任校验",
    )
    _download_missing_parts(store, doc, set(selected.values()), report)
    return {rel: (store.objects / sha, sha) for rel, sha in selected.items()}


def _extract_community_runner(
    store: ModelStore,
    profile_id: str,
    dest_dir: Path,
    report,
) -> dict[str, str]:
    """定位并校验受信任社区运行器压缩包，安全提取全部必需文件到 dest_dir。"""
    from .alphaark_community import COMMUNITY_RUNNER_SPECS

    spec = COMMUNITY_RUNNER_SPECS[profile_id]
    zip_name = spec["zip_name"]
    expected_exe_sha = catalog.RUNNERS[profile_id]
    require(spec["exe_sha256"] == expected_exe_sha, "受信任运行器摘要配置不一致")
    expected_files = set(spec["zip_files"])

    with tempfile.TemporaryDirectory(dir=store.home) as tmp:
        zpath: Path | None = None
        env_dir = os.environ.get("STRONGHOLD_COMMUNITY_RUNNERS_DIR", "").strip()
        if env_dir:
            env_root = Path(env_dir)
            require(_plain(env_root), "本地运行器目录包含符号链接或联接点")
            cand = env_root / zip_name
            if cand.exists() or not _plain(cand):
                require(_plain(cand) and cand.is_file(), "本地运行器压缩包类型异常或包含链接")
                zpath = cand
        if zpath is None:
            runners_map = fetch_runners_manifest(store, allow_network=True)
            info = runners_map.get(spec["runner_id"])
            require(info is not None, f"运行器清单缺少 {spec['runner_id']} 配置")
            require(bool(catalog._VERSION.fullmatch(info["tag"])), "远端运行器版本标签无效")
            require(info["runner_exe_sha256"] == expected_exe_sha, "远端运行器摘要未通过信任校验")
            require(info["asset"] == zip_name, "远端运行器文件名与预期不符")
            zpath = Path(tmp) / zip_name
            url = f"https://github.com/{catalog.REPOSITORY}/releases/download/{info['tag']}/{info['asset']}"
            report(f"下载受信任运行器 {zip_name}")
            catalog.download(
                url,
                zpath,
                info["size"],
                lambda n, _sz=max(1, info["size"]): report(
                    f"下载受信任运行器 · {min(100, n * 100 // _sz)}%"
                ),
            )
            require(zpath.stat().st_size == info["size"], "受信任运行器压缩包大小不匹配")
            require(digest(zpath) == info["sha256"], "受信任运行器压缩包 SHA-256 校验失败")

        extracted: dict[str, str] = {}
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                entries = zf.infolist()
                file_names: list[str] = []
                for info in entries:
                    if info.is_dir():
                        continue
                    mode = (info.external_attr >> 16) & 0o170000
                    require(mode != stat.S_IFLNK, "运行器压缩包包含符号链接")
                    require(not (info.flag_bits & 1), "运行器压缩包不支持加密条目")
                    require(catalog._safe_path(info.filename), f"运行器压缩包路径不安全：{info.filename}")
                    require(Path(info.filename).suffix.lower() != ".dll", "运行器压缩包禁止携带 DLL")
                    file_names.append(info.filename)
                require(len(file_names) == len(set(file_names)), "运行器压缩包包含重复条目")
                require(set(file_names) == expected_files, "运行器压缩包内容与预期文件集不符")
                total_written = 0
                for rel in sorted(expected_files):
                    zi = zf.getinfo(rel)
                    require(not (zi.flag_bits & 1), "运行器压缩包不支持加密条目")
                    require(zi.file_size <= catalog.MAX_PART, "运行器压缩包内文件超出大小上限")
                    out_path = dest_dir / rel
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    written = 0
                    with zf.open(zi) as src, out_path.open("wb") as out:
                        while chunk := src.read(256 * 1024):
                            written += len(chunk)
                            total_written += len(chunk)
                            require(written <= zi.file_size, f"运行器文件解压超出声明大小：{rel}")
                            require(total_written <= catalog.MAX_MODEL, "运行器压缩包解压总大小超出上限")
                            out.write(chunk)
                    require(written == zi.file_size, f"运行器文件解压大小异常：{rel}")
                    extracted[rel] = digest(out_path)
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            raise ModelError(f"受信任运行器压缩包损坏或无法读取（{type(exc).__name__}）") from exc

    require(extracted.get("alphaark_cpu.exe") == expected_exe_sha, "运行器 alphaark_cpu.exe 未通过信任校验")
    return extracted


def _install_alphaark_compat_native(
    store: ModelStore,
    db: sqlite3.Connection,
    pack: dict,
    report,
) -> str:
    """干净按需版下零下载复用 archettto_alphaark_v032 权重并补齐共享组件激活原版 AlphaArk。"""
    doc = _ensure_official_catalog(store, db)
    require("alphaark" in doc["models"], "正式目录缺少原版 AlphaArk 条目")
    alpha_item = doc["models"]["alphaark"]
    _download_missing_parts(store, doc, set(alpha_item["files"].values()), report)
    report("正在校验并激活原版 AlphaArk")
    now = int(time.time())
    body = _build_install_body(
        pack,
        target="native:alphaark",
        selectable_profile_id="alphaark",
        onnx_info=[],
    )
    store.activate(
        db,
        "alphaark",
        alpha_item,
        after_commit_db=lambda tx: _upsert_install(
            tx, pack["id"], alpha_item["version"], body, now, now
        ),
    )
    return f"{pack['name']} 已复用权重并激活原版 alphaark"


def assemble_community_native_pack(
    store: ModelStore,
    db: sqlite3.Connection,
    pack: dict,
    report,
) -> str:
    """双源拼装社区原生模型，通过临时目录真实 status 握手后再原子激活与登记。"""
    pack_id = pack["id"]
    if pack_id == ALPHAARK_COMPAT_PACK_ID:
        return _install_alphaark_compat_native(store, db, pack, report)

    profile_id = COMMUNITY_NATIVE_PACK_MAP.get(pack_id)
    require(bool(profile_id), "未注册的社区原生模型包")
    from .alphaark_community import (
        COMMUNITY_EXPECTED_STATUS,
        COMMUNITY_RUNNER_SPECS,
        check_community_native,
    )
    from .alphaark_runtime import AlphaArkRuntime

    spec = COMMUNITY_RUNNER_SPECS[profile_id]
    files = pack["files"]
    primary_sha = files[0]["sha256"]
    version = _derive_native_version(pack["version"], primary_sha)
    weight_rels = {entry["local_relpath"] for entry in files}
    need_placement_v020 = profile_id == "alphaark_cond_v031" and "placement-v0.2.0.genrs" not in weight_rels

    # 在创建临时目录前检查目标目录现状与同版本不可变契约。
    store.check_supported(profile_id)
    shared_map = _collect_shared_base_files(
        store, db, need_placement_v020=need_placement_v020, report=report
    )

    with tempfile.TemporaryDirectory(dir=store.home) as tmp:
        tmp_root = Path(tmp)
        prof_dir = tmp_root / profile_id
        prof_dir.mkdir(parents=True)

        # 源 2：共享 2.8.01 数据与评分器
        for rel, (src_path, sha) in shared_map.items():
            _copy_verified_to_path(src_path, prof_dir / rel, sha)

        # 源 3：受信任运行器与配套表（覆盖同路径数据如 runner_data/* 与 data/gain.json）
        report(f"正在校验并组装受信任运行器 {profile_id}")
        _extract_community_runner(store, profile_id, prof_dir, report)

        # 源 1：已验证落盘于 objects/ 的社区权重文件
        for entry in files:
            rel = entry["local_relpath"]
            sha = entry["sha256"]
            obj_path = store.objects / sha
            require(_plain(obj_path) and obj_path.is_file(), "社区权重对象缺失")
            _copy_verified_to_path(obj_path, prof_dir / rel, sha)

        # 写入 runner_profile.json
        profile_bytes = json.dumps(spec["profile_data"], ensure_ascii=False, indent=2).encode("utf-8")
        (prof_dir / "runner_profile.json").write_bytes(profile_bytes)

        # 生成全量 SHA-256 清单与模型库目录条目
        file_hashes: dict[str, str] = {}
        for p in sorted(prof_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(prof_dir).as_posix()
            if rel == "manifest.json":
                continue
            require(catalog._safe_path(rel), f"拼装产出了不安全路径：{rel}")
            file_hashes[rel] = digest(p)

        manifest_obj = {
            "api": 1,
            "variant": profile_id,
            "release_tag": pack["version"],
            "source_repo": pack["repo"],
            "sha256": file_hashes,
        }
        manifest_bytes = json.dumps(manifest_obj, ensure_ascii=False, indent=2).encode("utf-8")
        manifest_path = prof_dir / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        manifest_sha = digest(manifest_path)

        play_mode = "solo" if profile_id in COMMUNITY_SOLO_NATIVE_IDS else "both"
        item = {
            "name": NATIVE_PROFILES[profile_id].display_name,
            "description": _native_description(profile_id, pack),
            "version": version,
            "adapter": "alphaark",
            "play_mode": play_mode,
            "author": pack["repo"].split("/")[0],
            "files": {
                f"{profile_id}/manifest.json": manifest_sha,
                **{f"{profile_id}/{rel}": sha for rel, sha in file_hashes.items()},
            },
        }
        catalog.check_model(profile_id, item)
        check_community_native(profile_id, root=prof_dir, force=True)

        # 在提交正式目录前，对临时目录执行真实 status 握手验证。
        report(f"正在验证 {profile_id} 引擎握手")
        expected_status = COMMUNITY_EXPECTED_STATUS[profile_id]
        runner = AlphaArkRuntime(
            root=prof_dir,
            checker=partial(check_community_native, profile_id, root=prof_dir),
            expected_version=expected_status,
        )
        try:
            info = runner.request("status")
        finally:
            runner.close()
        require(
            all(info.get(k) == v for k, v in expected_status.items()),
            f"{profile_id} 引擎握手返回版本不匹配",
        )

        # 通过 store.activate 在同一 SQLite 事务内原子提交 models/<profile_id>/、versions/active 与 community_installs。
        report(f"正在原子激活 {profile_id}")
        now = int(time.time())
        body = _build_install_body(
            pack,
            target=f"native:{profile_id}",
            selectable_profile_id=profile_id,
            onnx_info=[],
        )
        store.activate(
            db,
            profile_id,
            item,
            source=tmp_root,
            after_commit_db=lambda tx: _upsert_install(tx, pack_id, version, body, now, now),
        )
    return f"{pack['name']} 已拼装并通过握手，已激活为 {profile_id} ({version})"


def verify_community_native_pack(
    store: ModelStore,
    db: sqlite3.Connection,
    pack: dict,
) -> str:
    """无外层锁复验已激活社区原生模型（避免与 community_verify 的 writer.lock 死锁）。"""
    native_key = _native_key_for(pack["id"])
    require(bool(native_key), "此社区模型不是受管原生模型")
    store.check_supported(native_key)
    item = store.active(db).get(native_key)
    require(item and _matches(store.models, native_key, item), "模型未登记、文件缺失或已更改")
    checked = _validated(store.models, native_key, item)
    with db:
        store._remember(db, native_key, checked)
    return f"{item['name']} 文件与推理接口校验通过"
