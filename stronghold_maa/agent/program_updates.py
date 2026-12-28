"""Opt-in GitHub release picker. Never replace the running application in place."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import zipfile

from .model_catalog import GAME, _GitHubRedirect
from .model_store import _plain

REPOSITORY = "bluenight258/arknights-stronghold-ai"
RELEASES_URL = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=100"
APP_VERSION = (Path(__file__).resolve().parents[1] / "VERSION").read_text("ascii").strip()
MAX_INDEX = 8 * 1024 * 1024
MAX_PAYLOAD = 2 * 1024**3
MAX_EXTRACTED = 6 * 1024**3
_TAG = re.compile(r"v(\d{1,4}(?:\.\d{1,4}){1,3})-(\d{1,4}(?:\.\d{1,4}){2,3})", re.ASCII)
_DIGEST = re.compile(r"sha256:([a-f0-9]{64})")
_CHUNK = 512 * 1024


class UpdateError(ValueError):
    pass


def _require(condition, text):
    if not condition:
        raise UpdateError(text)


def _version(value: str):
    return tuple(int(x) for x in value.split(".")) + (0,) * (3 - value.count("."))


def _app_version(value: str):
    """The old 8.x line ended with 8.3.6.0. Beta 0.8.37 starts a new series."""
    parts = _version(value)
    return (parts[0] != 8 and parts >= (0, 8, 37, 0), parts)


def _direction(value: str) -> int:
    target, current = _app_version(value), _app_version(APP_VERSION)
    return (target > current) - (target < current)


def _text(value, limit):
    if not isinstance(value, str):
        return ""
    return value.strip().replace("\r\n", "\n")[:limit]


def _package(asset, version):
    if not isinstance(asset, dict) or asset.get("state") != "uploaded":
        return None
    name, size = asset.get("name"), asset.get("size")
    if not isinstance(name, str) or type(size) is not int or not 0 < size <= MAX_PAYLOAD:
        return None
    checksum = _DIGEST.fullmatch(str(asset.get("digest")))
    if not checksum:
        return None
    # Match the tag exactly. The first public portable package used an unversioned name.
    formats = {
        f"StrongholdAI-V{version}-OnDemand-Setup-win64.exe": ("demand", "setup"),
        f"StrongholdAI-V{version}-OnDemand-Portable-win64.zip": ("demand", "portable"),
        f"StrongholdAI-V{version}-Setup-win64.exe": ("full", "setup"),
        f"StrongholdAI-V{version}-FullExperience-Portable-win64.zip": ("full", "portable"),
        f"StrongholdAI-V{version}-AlphaArk-Portable-win64.zip": ("alphaark", "portable"),
    }
    if version == "8.1":
        formats["StrongholdAI-Solo-AlphaArk-Portable-win64.zip"] = ("alphaark", "portable")
    if name not in formats:
        return None
    edition, kind = formats[name]
    return dict(name=name, kind=kind, edition=edition, size=size, sha256=checksum[1])


def parse_releases(raw: bytes) -> list[dict]:
    """Treat release descriptions as plain text and never accept server-provided URLs."""
    _require(len(raw) <= MAX_INDEX, "版本列表过大")
    try:
        releases = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise UpdateError("GitHub 版本列表格式异常") from exc
    _require(isinstance(releases, list) and len(releases) <= 100, "GitHub 版本列表无效")
    result = []
    seen = set()
    for release in releases:
        if (not isinstance(release, dict) or release.get("draft") is not False
                or release.get("prerelease") is not False or not isinstance(release.get("assets"), list)):
            continue
        tag = str(release.get("tag_name", ""))
        match = _TAG.fullmatch(tag)
        if not match or tag in seen:
            continue
        version, game = match.groups()
        packages = [item for a in release["assets"] if (item := _package(a, version))]
        if not packages or len({p["name"] for p in packages}) != len(packages):
            continue
        seen.add(tag)
        packages.sort(key=lambda p: (p["edition"] != "demand", p["kind"] != "setup", p["name"]))
        result.append(dict(tag=tag, version=version, game=game, name=_text(release.get("name"), 160),
                           date=_text(release.get("published_at"), 10),
                           notes=_text(release.get("body"), 8000), packages=packages))
    result.sort(key=lambda r: (_app_version(r["version"]), _version(r["game"])), reverse=True)
    _require(result, "没有找到附带 SHA-256 的 Windows 正式版")
    return result


def _get(url):
    request = Request(url, headers={"User-Agent": "StrongholdMAA-Updates/" + APP_VERSION,
                                    "Accept": "application/vnd.github+json" if url == RELEASES_URL else "*/*"})
    return build_opener(_GitHubRedirect).open(request, timeout=35)


def fetch_releases():
    with _get(RELEASES_URL) as response:
        return parse_releases(response.read(MAX_INDEX + 1))


def _hash(path: Path, check):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(_CHUNK):
            check()
            h.update(block)
    return h.hexdigest()


def _verify(path: Path, package: dict, check):
    _require(_plain(path) and path.is_file() and path.stat().st_size == package["size"]
             and _hash(path, check) == package["sha256"],
             "文件校验失败。请检查下载目录中的同名文件，移走后重试。")


def _publish(src: Path, dest: Path):
    """Do not overwrite files another process or a user may have created."""
    if os.name == "nt":
        src.rename(dest)
    else:
        os.link(src, dest)


def download(folder: Path, tag: str, package: dict, progress, check) -> Path:
    target = folder / package["name"]
    _require(_plain(target), "下载文件不能是链接")
    if target.exists():
        progress(0, "正在复核已下载文件")
        _verify(target, package, check)
        return target
    size = package["size"]
    _require(shutil.disk_usage(folder).free >= size + 32 * 1024**2, "下载目录可用空间不足")
    url = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{target.name}"
    with tempfile.TemporaryDirectory(dir=folder, prefix="download-") as temp:
        part = Path(temp) / "package.part"
        with _get(url) as response, part.open("xb") as out:
            digest = hashlib.sha256()
            while block := response.read(_CHUNK):
                check()
                _require(out.tell() + len(block) <= size, "下载大小超出 GitHub 发布记录")
                out.write(block)
                digest.update(block)
                progress(out.tell(), "正在下载")
            _require(out.tell() == size and digest.hexdigest() == package["sha256"],
                     "下载不完整或 SHA-256 不匹配，未保留本次下载")
        check()
        if os.name == "nt":
            # Preserve Windows security prompts on files obtained outside a browser.
            with open(str(part) + ":Zone.Identifier", "w", encoding="ascii") as zone:
                zone.write("[ZoneTransfer]\nZoneId=3\nHostUrl=" + url + "\n")
        _publish(part, target)
    return target


def unpack_portable(path: Path, check, progress) -> Path:
    """Extract only to a private, new directory. Never invoke any code from a ZIP."""
    dest = path.parent / "Portable"
    _require(_plain(dest) and not dest.exists(), "此版本已有 Portable 目录，请先打开下载目录查看")
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=path.parent) as temp:
        app = Path(temp) / "Portable"
        app.mkdir()
        entries = archive.infolist()
        total = sum(e.file_size for e in entries)
        _require(0 < len(entries) <= 40000 and 0 < total <= MAX_EXTRACTED, "便携包文件数量或大小异常")
        _require(shutil.disk_usage(app).free >= total + 32 * 1024**2, "解压空间不足")
        seen = set()
        done = 0
        for item in entries:
            check()
            parts = item.filename.removesuffix("/").split("/")
            _require(item.orig_filename == item.filename and not item.flag_bits & 1
                     and stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFDIR, stat.S_IFREG)
                     and all(p and not p.endswith((" ", ".")) and not re.search(r'[\\:<>"|?*\x00-\x1f]', p)
                             and not re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", p, re.I)
                             for p in parts), "便携包内存在不支持的路径或文件")
            relative = "/".join(parts).casefold()
            _require(relative not in seen, "便携包内有重复文件名")
            seen.add(relative)
            target = app.joinpath(*parts)
            _require(target.resolve().is_relative_to(app), "便携包路径无效")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as out:
                while block := source.read(_CHUNK):
                    check()
                    done += len(block)
                    _require(done <= total, "解压大小异常")
                    out.write(block)
            progress(done, "正在解压到新目录", total)
        _require(done == total and any(n.endswith("/stronghold_maa/web_ui.py")
                                      or n == "stronghold_maa/web_ui.py" for n in seen),
                 "未找到便携版作战台文件")
        check()
        app.rename(dest)
    return dest


def _open(path: Path):
    _require(os.name == "nt", "请在 Windows 上打开下载目录")
    os.startfile(str(path))


class ProgramUpdates:
    """One foreground-initiated operation per local controller. No startup network calls."""
    def __init__(self, root: Path, download_dir: Path | None = None):
        self.root = root
        self.download_dir = download_dir or Path.home() / "Downloads" / "StrongholdAI"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.releases: list[dict] = []
        self.job = dict(busy=False, action="", message="", failed=False, done=0,
                        total=0, target="", ready="", extracted=False)
        self.worker: threading.Thread | None = None

    def snapshot(self) -> dict:
        with self.lock:
            entries = [dict(r, direction=_direction(r["version"])) for r in self.releases]
            return dict(self.job, current=APP_VERSION, game=GAME, releases=entries,
                        demand=(self.root / "models.on-demand").is_file(),
                        windows=os.name == "nt")

    def _check(self):
        _require(not self.cancel.is_set(), "操作已取消")

    def _progress(self, done: int, message: str, total: int | None = None):
        with self.lock:
            self.job.update(done=done, message=message)
            if total is not None:
                self.job["total"] = total

    def _folder(self, tag: str):
        # Only fixed, validated tag and package names from the in-memory index can reach disk.
        folder = self.download_dir / tag
        for directory in (self.download_dir, folder):
            _require(_plain(directory), "更新目录不能是链接")
            directory.mkdir(parents=True, exist_ok=True)
        return folder

    def _run(self, action, tag, package):
        if action == "check":
            entries = fetch_releases()
            self._check()
            newer = _direction(entries[0]["version"]) > 0
            status = "有新版本可选" if newer else "暂无更高版本"
            with self.lock:
                ready = self.job["ready"]
                before = [(r["tag"], p) for r in self.releases for p in r["packages"] if p["sha256"] == ready]
                after = [(r["tag"], p) for r in entries for p in r["packages"] if p["sha256"] == ready]
                if len(after) != 1 or before != after:
                    self.job.update(ready="", extracted=False)
                self.releases = entries
            return f"{status}，共 {len(entries)} 个可选版本"
        folder = self._folder(tag)
        path = folder / package["name"]
        if action == "download":
            download(folder, tag, package, self._progress, self._check)
            with self.lock:
                self.job.update(ready=package["sha256"], done=package["size"],
                                extracted=(folder / "Portable").is_dir())
            return "SHA-256 校验通过，文件已就绪"
        if action == "folder":
            _open(folder)
            return "已打开下载目录"
        try:
            _verify(path, package, self._check)
        except (OSError, UpdateError):
            if not self.cancel.is_set():
                with self.lock:
                    self.job.update(ready="", extracted=False)
            raise
        self._check()
        if package["kind"] == "setup":
            _open(path)
            return "已请求打开安装程序。请保留原版并选择新的安装目录。"
        unpack_portable(path, self._check, self._progress)
        with self.lock:
            self.job["extracted"] = True
        return "已解压至新建的 Portable 目录。请打开下载目录，从新版目录启动。"

    def _work(self, action, tag, package):
        failed = False
        try:
            message = self._run(action, tag, package)
        except UpdateError as exc:
            failed, message = not self.cancel.is_set(), str(exc)
        except HTTPError as exc:
            failed = True
            message = ("GitHub 暂时限制了请求，请稍后重试" if exc.code in (403, 429)
                       else f"GitHub 请求失败（HTTP {exc.code}），请刷新版本列表后重试")
        except (OSError, zipfile.BadZipFile, EOFError, ValueError):
            failed, message = True, "操作未完成，请检查网络、下载目录权限和可用空间"
        except Exception:
            failed, message = True, "更新操作未完成，请稍后重试"
        with self.lock:
            if self.cancel.is_set() and failed:
                failed, message = False, "操作已取消"
            self.job.update(busy=False, action="", message=message, failed=failed)

    def submit(self, payload: dict) -> tuple[bool, str]:
        action = payload.get("action")
        if action not in ("check", "download", "cancel", "install", "folder"):
            return False, "未知更新请求"
        simple = action in ("check", "cancel")
        if set(payload) != ({"action"} if simple else {"action", "sha256"}):
            return False, "更新请求参数无效"
        with self.lock:
            if action == "cancel":
                if not self.job["busy"] or self.job["action"] not in ("check", "download", "unpack"):
                    return False, "当前没有可取消的操作"
                self.cancel.set()
                self.job["message"] = "正在取消"
                return True, "正在取消"
            if self.job["busy"]:
                return False, "请等待当前更新操作完成"
            tag, package, sha = "", None, payload.get("sha256", "")
            if not simple:
                choices = [(r["tag"], p) for r in self.releases for p in r["packages"] if p["sha256"] == sha]
                if len(choices) != 1:
                    return False, "请刷新并重新选择版本"
                tag, package = choices[0]
                if action != "download" and self.job["ready"] != sha:
                    return False, "请先下载并校验此版本"
                if action == "install" and package["kind"] == "portable":
                    action = "unpack"
            self.cancel.clear()
            message = {"check": "正在获取 GitHub 版本列表", "download": "正在准备下载",
                       "folder": "正在打开下载目录"}.get(action, "正在重新校验文件")
            self.job.update(busy=True, action=action, failed=False, message=message, target=sha,
                            done=0, total=package["size"] if action == "download" else 0)
            if action == "download":
                self.job.update(ready="", extracted=False)
            self.worker = threading.Thread(target=self._work, args=(action, tag, package), daemon=True)
            self.worker.start()
            return True, message
