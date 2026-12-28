"""Receive a bounded, same-origin selection. No server paths from the browser."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import tempfile

from .model_catalog import MAX_MODEL, MAX_PART, PLAY_MODES, ModelError, require
from .model_packages import MAX_ARCHIVE, SUFFIXES, read_package

MAX_HEADER = 4096
MAX_UPLOAD = MAX_HEADER + MAX_ARCHIVE
MEDIA_TYPE = "application/x-stronghold-model"


def _copy(stream, size: int, path: Path):
    with path.open("xb") as dest:
        while size:
            block = stream.read(min(size, 256 * 1024))
            require(block, "模型文件传输中断，请重新选择")
            dest.write(block)
            size -= len(block)


@contextmanager
def receive(stream, length: int, *, preview: bool):
    """One UTF-8 JSON line, then either a package or ONNX/facing/items in order."""
    require(0 < length <= MAX_UPLOAD, "模型请求大小无效")
    line = stream.readline(min(length, MAX_HEADER))
    require(line.endswith(b"\n"), "缺少模型信息或信息过长")
    try:
        header = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ModelError("模型信息格式无效") from exc
    require(isinstance(header, dict), "模型信息格式无效")
    size = length - len(line)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if header.get("kind") == "package":
            require(0 < size <= MAX_ARCHIVE, "模型包大小无效")
            if preview:
                require(set(header) == {"kind"}, "预览请求无效")
            else:
                require(set(header) == {"kind", "sha256"} and isinstance(header["sha256"], str)
                        and re.fullmatch("[a-f0-9]{64}", header["sha256"]), "请先预览模型包")
            path = root / "selected.shmodel"
            _copy(stream, size, path)
            yield path, header
            return

        require(not preview and header.get("kind") == "onnx"
                and set(header) - {"play_mode"} == {"kind", "id", "version", "name", "sizes"}
                and header.get("play_mode", "both") in PLAY_MODES
                and all(isinstance(header[k], str) for k in ("id", "version", "name")),
                "请选择 ONNX 和同名配套网络，或单个 .shmodel 模型包")
        sizes = header["sizes"]
        require(isinstance(sizes, list) and len(sizes) == len(SUFFIXES)
                and all(type(n) is int and 0 <= n <= MAX_PART for n in sizes)
                and sizes[0] and (not sizes[2] or sizes[1]) and sum(sizes) == size <= MAX_MODEL,
                "ONNX 文件大小或配套网络不匹配")
        for suffix, count in zip(SUFFIXES, sizes):
            if count:
                _copy(stream, count, root / ("selected" + suffix))
        yield root / "selected.onnx", header


def preview_package(path: Path) -> dict:
    key, item, sha = read_package(path)
    return {"id": key, "sha256": sha, "name": item["name"], "version": item["version"],
            "description": item["description"], "author": item["author"], "files": list(item["files"]),
            "play_mode": item["play_mode"]}
