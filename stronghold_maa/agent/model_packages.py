"""Portable, data-only ONNX packages for explicit local exchange."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile
import zlib

from . import model_adapters
from .model_catalog import GAME, MAX_MODEL, MAX_PART, ModelError, check_model, digest, require
from .model_store import _plain


SUFFIXES = (".onnx", ".facing.npz", ".item.npz")
MAX_MANIFEST = 8192
MAX_ARCHIVE = MAX_MODEL + 1024 * 1024
_FIELDS = {"schema", "game", "adapter", "id", "name", "description", "author", "version", "files"}


def _local_key(slug: str) -> str:
    require(isinstance(slug, str) and re.fullmatch("[a-z0-9][a-z0-9_-]{0,45}", slug),
            "模型 ID 需由小写英文、数字、下划线或连字符组成，首位为字母或数字，最多 46 位")
    return "local_" + slug


def _local_item(key: str, item: dict) -> None:
    for field in ("name", "version", "description", "author"):
        value = item[field]
        require(isinstance(value, str) and value == value.strip()
                and (not value or value.isprintable()), "模型信息包含无效文字")
    require(len(item["author"]) <= 80, "作者名过长")
    check_model(key, item)


def stage_onnx(folder: Path, path: Path, slug: str, version: str, name: str = "",
               description: str = "", author: str = "", play_mode: str = "both") -> tuple[str, dict]:
    """Take an isolated snapshot of just the main policy and named sidecars."""
    require(path.suffix == ".onnx", "请选择 .onnx 文件")
    key = _local_key(slug)
    item = dict(name=name or slug, description=description or "本地导入 · 通用 ONNX",
                author=author, version=version, adapter="onnx", play_mode=play_mode, files={})
    total = 0
    for suffix in SUFFIXES:
        source = path.with_suffix(suffix)
        if suffix != ".onnx" and not source.exists():
            continue
        require(_plain(source) and source.is_file(), "导入文件无效或包含链接")
        size = source.stat().st_size
        total += size
        require(0 < size <= MAX_PART and total <= MAX_MODEL, "导入文件为空或过大")
        target = folder / (key + suffix)
        shutil.copyfile(source, target)
        require(target.stat().st_size == size, "文件大小在导入期间发生变化")
        item["files"][target.name] = digest(target)
    _local_item(key, item)
    return key, item


def _entry(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def pack_onnx(path: Path, output: Path, slug: str, version: str, name: str = "",
              description: str = "", author: str = "", play_mode: str = "both") -> str:
    """Never include source paths, extra files or training checkpoints."""
    require(output.suffix == ".shmodel" and not output.exists(), "请指定尚不存在的 .shmodel 文件")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        key, item = stage_onnx(folder, path, slug, version, name, description, author, play_mode)
        model_adapters.validate(folder, key, item)
        files = {"model" + filename[len(key):]: sha for filename, sha in item["files"].items()}
        manifest = dict(item, schema=1, game=GAME, id=slug, files=files)
        raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        require(len(raw) <= MAX_MANIFEST, "模型清单过大")
        archive = folder / "output.shmodel"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr(_entry("model.json"), raw)
            for entry in files:
                with (folder / (key + entry[5:])).open("rb") as src, package.open(_entry(entry), "w") as dst:
                    shutil.copyfileobj(src, dst, 256 * 1024)
        require(archive.stat().st_size <= MAX_ARCHIVE, "模型包过大")
        with output.open("xb") as dst:
            with archive.open("rb") as src:
                shutil.copyfileobj(src, dst, 256 * 1024)
        return digest(output)


def _unique(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "模型清单有重复字段")
    return values


def _contents(archive: zipfile.ZipFile) -> tuple[str, dict]:
    entries = archive.infolist()
    names = set(archive.namelist())
    allowed = {"model.json", *("model" + suffix for suffix in SUFFIXES)}
    require(len(entries) == len(names) and {"model.json", "model.onnx"} <= names <= allowed,
            "模型包只能包含清单、ONNX 及同名附属网络")
    total = 0
    for entry in entries:
        require(entry.orig_filename == entry.filename and not entry.flag_bits & 1
                and entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG),
                "模型包包含链接、加密文件或不支持的压缩格式")
        if entry.filename == "model.json":
            require(0 < entry.file_size <= MAX_MANIFEST, "模型清单大小异常")
        else:
            total += entry.file_size
            require(0 < entry.file_size <= MAX_PART and total <= MAX_MODEL, "模型文件为空或过大")
    manifest = json.loads(archive.read("model.json").decode("utf-8"), object_pairs_hook=_unique)
    require(isinstance(manifest, dict) and set(manifest) - {"play_mode"} == _FIELDS
            and type(manifest["schema"]) is int and manifest["schema"] == 1
            and manifest["game"] == GAME and manifest["adapter"] == "onnx",
            "模型包协议、游戏版本或适配器不兼容")
    key = _local_key(manifest["id"])
    files = manifest["files"]
    require(isinstance(files, dict) and set(files) == names - {"model.json"}
            and all(isinstance(sha, str) for sha in files.values()), "清单与包内文件不符")
    item = {k: manifest[k] for k in ("adapter", "name", "version", "description", "author")}
    item["play_mode"] = manifest.get("play_mode", "both")
    item["files"] = {key + entry[5:]: sha for entry, sha in files.items()}
    _local_item(key, item)
    return key, item


def read_package(path: Path, folder: Path | None = None, expected: str = "") -> tuple[str, dict, str]:
    """Preview metadata without inference. If staging, verify each fixed destination."""
    require(path.suffix == ".shmodel" and _plain(path) and path.is_file()
            and 0 < path.stat().st_size <= MAX_ARCHIVE, "请选择有效的 .shmodel 文件")
    try:
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
            require(not expected or sha == expected, "模型包摘要不匹配，请重新选择文件")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                key, item = _contents(archive)
                if folder is not None:
                    for name, checksum in item["files"].items():
                        target = folder / name
                        with archive.open("model" + name[len(key):]) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst, 256 * 1024)
                        require(digest(target) == checksum, f"模型文件摘要不匹配 {name}")
        return key, item, sha
    except ModelError:
        raise
    except (zipfile.BadZipFile, zlib.error, ValueError, RecursionError, EOFError, NotImplementedError) as exc:
        raise ModelError("无法读取模型包，请检查文件是否完整") from exc


def check_package(path: Path, expected: str = "") -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        key, item, sha = read_package(path, Path(tmp), expected)
        interface = model_adapters.validate(Path(tmp), key, item)
        return dict(item, id=key, sha256=sha, interface=interface)
