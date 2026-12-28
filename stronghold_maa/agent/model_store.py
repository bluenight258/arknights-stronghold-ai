"""Local model versions and recoverable activation in the legacy models/ layout."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile

from . import model_adapters
from .model_catalog import ModelError, check_model, digest, parse_catalog, require, same_version_data
from .model_registry import RETIRED_PACKAGE_IDS
from .runtime import LockBusy, debug_dir, file_lock


def _plain(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return True
    return not (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _units(key: str, item: dict) -> tuple[str, ...]:
    if item["adapter"] == "alphaark":
        return (key,)
    return (key + ".onnx", key + ".facing.npz", key + ".item.npz")


def _check_tree(path: Path):
    require(_plain(path), "模型目录包含链接，已取消操作")
    if path.is_dir():
        for child in path.iterdir():
            _check_tree(child)


def _matches(models: Path, key: str, item: dict) -> bool:
    found = set()
    for name in _units(key, item):
        unit = models / name
        _check_tree(unit)
        if unit.is_dir():
            if any(not any(p.iterdir()) for p in unit.rglob("*") if p.is_dir()):
                return False
            found.update(p.relative_to(models).as_posix() for p in unit.rglob("*") if p.is_file())
        elif unit.exists():
            found.add(name)
    return found == item["files"].keys() and all(
        digest(models / name) == sha for name, sha in item["files"].items())


def _validated(root, key, item):
    # Only persist interface information measured on these exact local files.
    checked = dict(item)
    checked.pop("interface", None)
    signature = model_adapters.validate(root, key, item)
    if signature:
        checked["interface"] = signature
    return checked


def _manifest(key, raw):
    value = json.loads(raw)
    check_model(key, value)
    return value


class ModelStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.models = self.root / "models"
        self.home = self.root / "model_library"
        self.objects = self.home / "objects"
        self.db = self.home / "models.sqlite3"
        self.swap = self.home / "activation"
        self.marker = self.swap / ".model-activation"

    @contextmanager
    def connect(self):
        for path in (self.home, self.objects, self.db, self.models):
            require(_plain(path), "模型目录不能是符号链接或联接点")
        self.objects.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db, timeout=4)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS catalog (slot INTEGER PRIMARY KEY, body BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS versions (
                    id TEXT, version TEXT, body TEXT NOT NULL, PRIMARY KEY(id, version));
                CREATE TABLE IF NOT EXISTS active (id TEXT PRIMARY KEY, version TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pending (id TEXT PRIMARY KEY, body TEXT, previous TEXT);
                CREATE TABLE IF NOT EXISTS community_installs (
                    pack_id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    body TEXT NOT NULL,
                    installed_at INTEGER NOT NULL,
                    verified_at INTEGER NOT NULL
                );
            """)
            yield db

    @contextmanager
    def writing(self):
        with self.connect() as db:
            try:
                with file_lock(self.home / "writer.lock", timeout=0):
                    if self.swap.exists() or db.execute("SELECT 1 FROM pending").fetchone():
                        with self._live_guard():
                            self._recover(db)
                    yield db
            except LockBusy as exc:
                raise ModelError("模型库正忙，请稍后重试") from exc

    @contextmanager
    def _live_guard(self):
        try:
            with file_lock(debug_dir(self.root) / "run_live.lock", timeout=0):
                yield
        except LockBusy as exc:
            raise ModelError("请先停止实机任务，再切换模型版本") from exc

    @staticmethod
    def catalog(db):
        row = db.execute("SELECT body FROM catalog WHERE slot=1").fetchone()
        return parse_catalog(row[0]) if row else None

    @staticmethod
    def versions(db, key: str):
        return {version: _manifest(key, body) for version, body in db.execute(
            "SELECT version, body FROM versions WHERE id=? ORDER BY rowid DESC", (key,))}

    def active(self, db):
        return {key: _manifest(key, body) for key, body in db.execute(
            "SELECT id, body FROM versions JOIN active USING(id,version)")}

    def onnx_entries(self):
        if not self.db.is_file():
            return {}
        with self.connect() as db:
            return {key + ".onnx": item for key, item in self.active(db).items()
                    if item["adapter"] == "onnx" and not self.protected(key)}

    def check_play_mode(self, path: str | Path, mode: str, *, verify_files: bool = False):
        """Apply mode restrictions to registered ONNX files, including saved selections."""
        model = Path(path)
        if model.suffix.lower() != ".onnx":
            return
        self.check_supported(model.stem.lower())
        if not self.db.is_file():
            return
        if not model.is_absolute():
            model = self.root / model
        if model.parent.resolve() != self.models.resolve():
            return
        key = model.stem.lower()
        try:
            with self.connect() as db:
                row = db.execute("SELECT body FROM versions JOIN active USING(id,version) WHERE id=?",
                                 (key,)).fetchone()
            item = _manifest(key, row[0]) if row else None
        except (sqlite3.Error, OSError, KeyError, TypeError, ValueError) as exc:
            raise ModelError("无法读取本机模型登记信息，请检查模型库") from exc
        if item and item["adapter"] == "onnx":
            if item.get("play_mode", "both") not in ("both", mode):
                supported = "单人" if item["play_mode"] == "solo" else "联机"
                raise ModelError(f"{item['name']} 仅支持{supported}模式，请切换玩法或选择其他模型")
            if verify_files:
                try:
                    matches = _matches(self.models, key, item)
                except OSError as exc:
                    raise ModelError("无法读取模型文件，请检查目录权限") from exc
                require(matches, "模型文件缺失或已更改，请先在模型库校验")

    def protected(self, key):
        return key in RETIRED_PACKAGE_IDS or ((self.root / "alphaark.only").exists() and key != "alphaark")

    def check_supported(self, key):
        require(key not in RETIRED_PACKAGE_IDS, "此模型已下架，请在模型库重新选用其他模型。原文件已保留。")
        require(not self.protected(key), "此精简版只支持原版 AlphaArk")

    def exists(self, key, item):
        return any((self.models / name).exists() for name in _units(key, item))

    def _recover(self, db):
        """The pending row is committed before the first rename, cleared with active."""
        _check_tree(self.swap)
        require(self.marker.is_file(), "模型切换暂存目录异常，请保留文件并检查")
        for key, raw, previous in db.execute("SELECT id, body, previous FROM pending").fetchall():
            item = _manifest(key, raw)
            before = set(json.loads(previous))
            for name in _units(key, item):
                saved = self.swap / "old" / name
                staged = self.swap / "new" / name
                target = self.models / name
                if saved.exists() or name not in before:
                    if target.exists():
                        require(not staged.exists(), "恢复时发现外部文件，已停止")
                        target.rename(staged)
                    if saved.exists():
                        saved.rename(target)
            with db:
                db.execute("DELETE FROM pending WHERE id=?", (key,))
        if self.swap.is_dir():
            shutil.rmtree(self.swap)

    def _publish(self, db, key, item, *, after_commit_db=None):
        units = _units(key, item)
        before = [n for n in units if (self.models / n).exists()]
        old = self.swap / "old"
        old.mkdir()
        body = json.dumps(item, ensure_ascii=False)
        with db:
            db.execute("INSERT INTO pending VALUES(?,?,?)", (key, body, json.dumps(before)))
        for name in before:
            (self.models / name).rename(old / name)
        for name in units:
            staged = self.swap / "new" / name
            if staged.exists():
                staged.rename(self.models / name)
        with db:
            self._remember(db, key, item)
            db.execute("DELETE FROM pending WHERE id=?", (key,))
            if after_commit_db is not None:
                after_commit_db(db)

    @staticmethod
    def _remember(db, key, item):
        db.execute("INSERT INTO versions VALUES(?,?,?) "
                   "ON CONFLICT(id,version) DO UPDATE SET body=excluded.body",
                   (key, item["version"], json.dumps(item, ensure_ascii=False)))
        db.execute("INSERT OR REPLACE INTO active VALUES(?,?)", (key, item["version"]))

    def check_target(self, db, key, item):
        check_model(key, item)
        self.check_supported(key)
        past = self.versions(db, key).get(item["version"])
        require(not past or same_version_data(past, item), "同一版本的内容发生变化，请使用新版本号")
        current = self.active(db).get(key)
        if self.exists(key, item):
            require(_matches(self.models, key, current or item),
                    "已有本地模型与记录不符，为保护原文件已停止。请先在其他目录备份并移走该模型。")
        return current

    def adopt(self, db, key, item, *, after_commit_db=None):
        """Register matching manually installed packages without rewriting any file."""
        with self._live_guard():
            require(_matches(self.models, key, item), "本地模型与目录版本不符")
            item = _validated(self.models, key, item)
            with tempfile.TemporaryDirectory(dir=self.home) as tmp:
                for name, sha in item["files"].items():
                    if self.cached(sha):
                        continue
                    copy = Path(tmp) / sha
                    shutil.copyfile(self.models / name, copy)
                    require(digest(copy) == sha, "本地模型在导入期间发生变化")
                    copy.replace(self.objects / sha)
            with db:
                self._remember(db, key, item)
                if after_commit_db is not None:
                    after_commit_db(db)

    def cached(self, sha):
        path = self.objects / sha
        return _plain(path) and path.is_file() and digest(path) == sha

    def recover_before_start(self):
        if self.swap.exists():
            # Only an interrupted writer can have left a staging area. If one
            # is still active, writing() rejects this start without touching it.
            with self.writing():
                pass

    def activate(self, db, key, item, *, source: Path | None = None, after_commit_db=None):
        self.check_target(db, key, item)
        new = self.swap / "new"
        self.swap.mkdir()
        self.marker.touch(exist_ok=False)
        try:
            new.mkdir()
            for name, sha in item["files"].items():
                src = source / name if source else self.objects / sha
                require(_plain(src) and src.is_file(), f"缓存缺失或损坏，请重新安装 {key}")
                target = new / name
                target.parent.mkdir(parents=True, exist_ok=True)
                # Training/export scripts can edit legacy paths in place. Keep
                # mutable working files independent from other models and rollback.
                shutil.copyfile(src, target)
                require(digest(target) == sha, f"模型文件损坏，请重新安装 {key}")
            item = _validated(new, key, item)
            if source:
                # Cache a trusted local snapshot only after the whole package passed.
                for name, sha in item["files"].items():
                    (source / name).replace(self.objects / sha)
            with self._live_guard():
                self.models.mkdir(exist_ok=True)
                self.check_target(db, key, item)
                try:
                    self._publish(db, key, item, after_commit_db=after_commit_db)
                finally:
                    self._recover(db)
        finally:
            if self.swap.exists() and not db.execute("SELECT 1 FROM pending").fetchone():
                shutil.rmtree(self.swap)
