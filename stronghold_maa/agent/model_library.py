"""On-demand catalog sync, shared components, offline imports and rollback."""
from __future__ import annotations

from pathlib import Path
import re
import tempfile

from . import model_catalog as catalog
from .model_catalog import require
from .model_feeds import apply_catalog
from .model_packages import read_package, stage_onnx
from .model_registry import package_profiles
from .model_store import ModelStore, _matches, _plain, _validated


def _parts(doc, item, cached):
    needed = set(item["files"].values()) - cached
    return {name: part for name, part in doc["parts"].items()
            if any(sha in needed for sha, size in part["entries"].values())}


def _silent(message):
    pass


class ModelLibrary(ModelStore):
    def _sync(self, db, source=None):
        with tempfile.TemporaryDirectory(dir=self.home) as tmp:
            if source is None:
                path = Path(tmp) / "catalog.json"
                catalog.download(catalog.CATALOG_URL, path, catalog.MAX_CATALOG, lambda n: None)
            else:
                path = source / "catalog.json"
            require(path.is_file() and path.stat().st_size <= catalog.MAX_CATALOG,
                    "缺少有效的 catalog.json")
            raw = path.read_bytes()
        with db:
            db.execute("BEGIN IMMEDIATE")
            return apply_catalog(self, db, raw, offline=source is not None)

    def sync(self, source=None):
        with self.writing() as db:
            doc = self._sync(db, source)
            count = sum(not self.protected(key) for key in doc["models"])
            return f"目录已更新，共 {count} 个模型包"

    def list(self):
        if not self.db.exists():
            return {"sequence": 0, "models": []}
        with self.connect() as db:
            doc = self.catalog(db) or {"sequence": 0, "models": {}, "parts": {}}
            active = self.active(db)
            result = []
            # This is a size estimate only. Before activation every blob is hashed.
            cached = {p.name for p in self.objects.iterdir() if _plain(p) and p.is_file()}
            for key, item in (doc["models"] | {k: v for k, v in active.items()
                                               if k not in doc["models"]}).items():
                if self.protected(key):
                    continue
                versions = self.versions(db, key)
                installed = active.get(key, {}).get("version")
                present = self.exists(key, item)
                parts = _parts(doc, item, cached)
                result.append({
                    "id": key, "name": item["name"], "description": item["description"],
                    "adapter": item["adapter"], "version": item["version"],
                    "installed": installed if present else None,
                    "present": present, "versions": list(versions),
                    "download_bytes": sum(p["size"] for p in parts.values()),
                    "published": key in doc["models"],
                    "profiles": package_profiles(key, item["adapter"]),
                    "interface": active.get(key, {}).get("interface") if present else None,
                    "author": item.get("author", ""),
                    "play_mode": (active.get(key) or item).get("play_mode", "both"),
                    "facing": key + ".facing.npz" in (active.get(key) or item)["files"],
                    "items": key + ".item.npz" in (active.get(key) or item)["files"],
                })
            return {"sequence": doc["sequence"], "models": result}

    def install(self, key: str, source: Path | None = None, report=_silent, *, expected_version=""):
        require(re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key), "模型 ID 无效")
        self.check_supported(key)
        with self.writing() as db:
            doc = self._sync(db, source) if source else self.catalog(db) or self._sync(db)
            require(key in doc["models"], "目录中没有此模型")
            item = doc["models"][key]
            require(not expected_version or item["version"] == expected_version, "模型版本已更新，请重新确认后再安装")
            active = self.check_target(db, key, item)
            if self.exists(key, item) and (not active or active["version"] == item["version"]):
                self.adopt(db, key, item)
                return "已核验并登记现有模型"
            cached = {sha for sha in set(item["files"].values()) if self.cached(sha)}
            parts = _parts(doc, item, cached)
            total = sum(part["size"] for part in parts.values())
            done = 0
            for i, (asset, part) in enumerate(parts.items(), 1):
                with tempfile.TemporaryDirectory(dir=self.home) as tmp:
                    folder = Path(tmp)
                    label = f"组件 {i}/{len(parts)}"
                    report(label)
                    if source:
                        path = source / asset
                        require(path.is_file(), f"离线目录缺少 {asset}")
                    else:
                        path = folder / asset
                        catalog.download(catalog.asset_url(asset, part), path, part["size"],
                                         lambda n: report(f"{label} · {(done+n)*100//total}%"))
                    catalog.unpack(path, part, self.objects, folder)
                    done += part["size"]
            report("正在校验模型和推理接口")
            self.activate(db, key, item)
            return f"{item['name']} {item['version']} 已安装"

    def use(self, key: str, version: str):
        self.check_supported(key)
        with self.writing() as db:
            item = self.versions(db, key).get(version)
            require(item, "此版本未在本机安装")
            self.activate(db, key, item)
            return f"已切换至 {item['name']} {version}"

    def verify(self, key: str):
        self.check_supported(key)
        with self.writing() as db:
            item = self.active(db).get(key)
            require(item and _matches(self.models, key, item), "模型未登记、文件缺失或已更改")
            checked = _validated(self.models, key, item)
            with db:
                self._remember(db, key, checked)
            return f"{item['name']} 文件与推理接口校验通过"

    def _import(self, db, folder, key, item):
        self.activate(db, key, item, source=folder)
        return f"已导入 {key} {item['version']}"

    def import_onnx(self, path: Path, slug: str, version: str, name: str = "", play_mode: str = "both"):
        with self.writing() as db, tempfile.TemporaryDirectory(dir=self.home) as tmp:
            folder = Path(tmp)
            key, item = stage_onnx(folder, path, slug, version, name, play_mode=play_mode)
            return self._import(db, folder, key, item)

    def import_package(self, path: Path, expected: str = ""):
        with self.writing() as db, tempfile.TemporaryDirectory(dir=self.home) as tmp:
            folder = Path(tmp)
            key, item, _ = read_package(path, folder, expected)
            return self._import(db, folder, key, item)
