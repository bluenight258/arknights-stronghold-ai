"""Fixed-origin model catalog and bounded, hash-checked release downloads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

from .model_registry import (
    ALPHAARK_COND_V031_ID,
    COMMUNITY_SOLO_NATIVE_IDS,
    NATIVE_CARRY_IDS,
    SIRACUSA_V23_ID,
    VICTORIA_V1_ID,
    reserved_onnx_name,
)

GAME = "2.8.01"
PLAY_MODES = ("both", "solo", "coop")
REPOSITORY = "bluenight258/arknights-stronghold-models"
# The older client rejects an entire catalog containing an unknown native ID.
# Its original catalog.json stays independently usable on the same branch.
CATALOG_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/main/v4/catalog.json"
BOOTSTRAP_SHA256 = "666634508b7f6a06b5fcdec063098110649906f9c17d049803dd68d0cc394dc2"
R2_SHA256 = "33ce75b0572bb05f0710bd6a32ba4232a6e56dba975e500ff427ee6cd3e4fb35"
MAX_CATALOG = 2 * 1024 * 1024
MAX_PART = 256 * 1024 * 1024
MAX_MODEL = 512 * 1024 * 1024
# An online catalog cannot add an executable, change runner family or supply a DLL.
_DUAL = "91c43981889fa063cd17fcd31beeba2c991f7d7b377ce6099d6d1250e35b29fc"
_BASE = "dc607e265491861572e44cc4a417c68198462b1d2c2d5d1fe8597acc6db99d33"
COND_RUNNER_SHA256 = "9b1c44e1e9b39f54bf45951b4092ed845dfff58ae259cc17c9e5c4570fa7ab22"
SIRACUSA_RUNNER_SHA256 = "3e4db7955f705fb22cdbede82869b951e1ed172aa84430db046db75f8b328bf5"
RUNNERS = {
    "alphaark": _BASE, "alphaark_stable": _BASE,
    "alphaark_bloodwolf": "98170058c3dd98be8c5ce733bac4505711bb5ec45e90b1d85f67d6f4cd3a19d3",
    "alphaark_rain_hs5": "82c20d2e9af4ad5cc337a237b2dbbef917b1adeb79d16d782efa33ebe20b1658",
    ALPHAARK_COND_V031_ID: COND_RUNNER_SHA256,
    SIRACUSA_V23_ID: SIRACUSA_RUNNER_SHA256,
    VICTORIA_V1_ID: SIRACUSA_RUNNER_SHA256,
    **dict.fromkeys(NATIVE_CARRY_IDS, _DUAL), "unified_metav3": _DUAL,
}
_VERSION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
_HASH = re.compile(r"[a-f0-9]{64}")


class ModelError(ValueError):
    pass


def shared_data(models: Path, *tables: str) -> Path:
    """The 2.8.01 packages ship identical game data, independent of the runner."""
    for key in RUNNERS:
        data = models / key / "data"
        if all((data / name).is_file() for name in tables):
            return data
    return models / "alphaark" / "data"


def require(ok, message="模型目录格式错误"):
    if not ok:
        raise ModelError(message)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _safe_path(name: str) -> bool:
    return (len(name) <= 190 and all(
        re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,99}", part)
        and not part.endswith(".")
        and not re.fullmatch(r"(?:aux|con|prn|nul|com[1-9]|lpt[1-9])(?:\..*)?", part, re.I)
        for part in name.split("/")))


def same_version_data(a: dict, b: dict) -> bool:
    return (a["files"] == b["files"] and a["adapter"] == b["adapter"]
            and a.get("play_mode", "both") == b.get("play_mode", "both"))


def check_model(key: str, item: dict) -> None:
    require(re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key) and _safe_path(key))
    require(isinstance(item["version"], str) and _VERSION.fullmatch(item["version"]),
            "版本号只可使用英文、数字、点、下划线和连字符，首位为字母或数字，最多 64 位")
    require(all(isinstance(item[k], str) and 0 < len(item[k]) <= n
                for k, n in (("name", 80), ("description", 400))))
    files = item["files"]
    require(isinstance(files, dict) and 0 < len(files) <= 512)
    require(len(set(map(str.lower, files))) == len(files))
    for name, sha in files.items():
        require(_safe_path(name) and _HASH.fullmatch(sha), "模型路径或摘要无效")
    require(item.get("play_mode", "both") in PLAY_MODES, "模型适用玩法无效")
    if item["adapter"] == "onnx":
        require(not reserved_onnx_name(key), "ONNX ID 不能包含原生引擎保留名称")
        require(key + ".onnx" in files and set(files) <= {
            key + ".onnx", key + ".facing.npz", key + ".item.npz"})
        require(key + ".item.npz" not in files or key + ".facing.npz" in files)
        return
    if key in COMMUNITY_SOLO_NATIVE_IDS:
        require(item.get("play_mode", "both") == "solo", "此社区原生模型仅支持单人模式")
    else:
        require(item.get("play_mode", "both") == "both", "原生配置的玩法由客户端确定")
    require(item["adapter"] == "alphaark" and key in RUNNERS, "此版本不支持该模型适配器")
    require(key + "/manifest.json" in files)
    engines = {key + "/alphaark_cpu.exe"}
    if key == "unified_metav3":
        engines.add(key + "/carry_v61/alphaark_cpu.exe")
    require(all(files.get(name) == RUNNERS[key] for name in engines), "原生引擎未通过信任校验")
    for name in files:
        require(name.startswith(key + "/") and (name in engines or Path(name).suffix in {
            "", ".json", ".genrs", ".bin", ".0", ".2", ".zip", ".pt", ".md", ".upstream", ".default"
        }), "模型包含不受支持的文件")


def parse_catalog(raw: bytes) -> dict:
    try:
        require(len(raw) <= MAX_CATALOG)
        doc = json.loads(raw)
        require(doc["schema"] == 1 and doc["game"] == GAME, "模型目录与当前程序不兼容")
        require(type(doc["sequence"]) is int and doc["sequence"] > 0)
        require(0 < len(doc["parts"]) <= 512 and 0 < len(doc["models"]) <= 512)
        sizes = {}
        for asset, part in doc["parts"].items():
            require(_safe_path(asset) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}\.zip", asset))
            require(_VERSION.fullmatch(part["tag"]) and _HASH.fullmatch(part["sha256"]))
            require(type(part["size"]) is int and 0 < part["size"] <= MAX_PART)
            total = 0
            for path, (sha, size) in part["entries"].items():
                require(_safe_path(path) and _HASH.fullmatch(sha) and sha not in sizes)
                require(type(size) is int and 0 <= size <= MAX_PART)
                sizes[sha] = size
                total += size
            require(0 < total <= MAX_MODEL)
        referenced = set()
        for key, item in doc["models"].items():
            require(not key.startswith("local_"))
            check_model(key, item)
            require(sum(sizes[sha] for sha in item["files"].values()) <= MAX_MODEL)
            referenced.update(item["files"].values())
        require(referenced == set(sizes))
        return doc
    except ModelError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
        raise ModelError("模型目录无效，请检查模型源或更新程序") from exc


class _GitHubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        p = urlsplit(newurl)
        require(p.scheme == "https" and p.hostname in {
            "github.com", "release-assets.githubusercontent.com",
            "objects.githubusercontent.com", "raw.githubusercontent.com",
        }, "拒绝来自未知站点的模型下载")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, dest: Path, limit: int, report) -> None:
    request = Request(url, headers={"User-Agent": "StrongholdMAA-ModelLibrary/1"})
    try:
        with build_opener(_GitHubRedirect).open(request, timeout=35) as src, dest.open("wb") as out:
            while chunk := src.read(256 * 1024):
                require(out.tell() + len(chunk) <= limit, "下载超出声明大小")
                out.write(chunk)
                report(out.tell())
    except OSError as exc:
        code = getattr(exc, "code", None)
        detail = f"HTTP {code}" if code else type(exc).__name__
        raise ModelError(f"无法下载模型资源（{detail}），请检查网络或使用离线导入") from exc


def _check_community_url(url: str) -> None:
    """校验社区下载 URL（含重定向目标）必须符合白名单 HTTPS 规则。"""
    from .model_feeds import _allowed_download_url
    require(_allowed_download_url(url), "拒绝来自未知站点或非 HTTPS 的社区模型下载")


class _CommunityRedirect(HTTPRedirectHandler):
    """社区模型下载重定向守卫：逐跳执行与初始 URL 完全一致的白名单校验。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_community_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_community(url: str, dest: Path, limit: int, report) -> None:
    """按白名单 HTTPS 与大小上限下载社区权重文件，失败时清理半截文件且不泄露 URL。"""
    _check_community_url(url)
    require(type(limit) is int and limit > 0, "下载大小限制无效")
    request = Request(url, headers={"User-Agent": "StrongholdMAA-ModelLibrary/1"})
    try:
        with build_opener(_CommunityRedirect).open(request, timeout=35) as src, dest.open("wb") as out:
            while chunk := src.read(256 * 1024):
                require(out.tell() + len(chunk) <= limit, "下载超出声明大小")
                out.write(chunk)
                report(out.tell())
    except OSError as exc:
        dest.unlink(missing_ok=True)
        code = getattr(exc, "code", None)
        detail = f"HTTP {code}" if code else type(exc).__name__
        raise ModelError(f"无法下载社区模型资源（{detail}），请检查网络或确认本地缓存") from exc
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def asset_url(asset: str, part: dict) -> str:
    return f"https://github.com/{REPOSITORY}/releases/download/{part['tag']}/{asset}"


def unpack(path: Path, part: dict, objects: Path, temp: Path) -> None:
    """Only write hash-named objects. Never extract archive paths or execute content."""
    require(path.stat().st_size == part["size"] and digest(path) == part["sha256"],
            f"组件校验失败 {path.name}")
    with zipfile.ZipFile(path) as archive:
        entries = part["entries"]
        require(len(archive.infolist()) == len(entries) and set(archive.namelist()) == set(entries),
                "压缩包与目录不一致")
        for name, (sha, size) in entries.items():
            info = archive.getinfo(name)
            require(info.file_size == size and not info.is_dir(), "文件大小与目录不一致")
            candidate = temp / sha
            with archive.open(info) as src, candidate.open("wb") as out:
                while chunk := src.read(256 * 1024):
                    out.write(chunk)
            require(candidate.stat().st_size == size and digest(candidate) == sha,
                    f"模型文件校验失败 {name}")
            candidate.replace(objects / sha)
