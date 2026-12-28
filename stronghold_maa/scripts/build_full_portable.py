"""Combine a verified on-demand release and its public catalog for offline distribution.

Never copy a user's working tree, logs, settings or training directories.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

MAA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAA), str(MAA.parent / "stronghold_rl_ai")]

from agent.model_catalog import BOOTSTRAP_SHA256, GAME, digest, parse_catalog, require
from agent.model_library import ModelLibrary
from agent.model_registry import package_profiles


def check_program(archive: zipfile.ZipFile, version: str) -> dict[str, zipfile.ZipInfo]:
    files = {}
    seen = set()
    for entry in archive.infolist():
        top, _, name = entry.filename.partition("/")
        require(top == f"StrongholdAI-V{version}-OnDemand-Portable", "便携版根目录或版本有误")
        if entry.is_dir():
            continue
        path = PurePosixPath(name)
        require(name and path.as_posix() == name and not path.is_absolute() and ".." not in path.parts
                and ":" not in name and "\\" not in name and name.casefold() not in seen
                and entry.external_attr >> 28 != 10, "便携包内存在不安全或重复的文件名")
        seen.add(name.casefold())
        require(not name.casefold().startswith(("stronghold_maa/models/", "stronghold_maa/model_library/",
                                                "stronghold_maa/debug/")), "请使用空白按需版")
        files[name] = entry
    require({"runtime/python/python.exe", "stronghold_maa/models.on-demand", "离线自检.bat",
             "启动桌面端控制台.bat", "使用说明.md", "stronghold_maa/VERSION"} <= files.keys()
            and archive.read(files["stronghold_maa/VERSION"]).strip() == version.encode(),
            "请选择相符的按需便携版")
    return files


def stage(root: Path, assets: Path, doc: dict) -> dict[str, Path]:
    """Only emit the fresh registry, published files and verified rollback objects."""
    lib = ModelLibrary(root)
    require(not root.exists(), "需使用全新的模型目录")
    root.mkdir()
    files = {}
    for key, item in doc["models"].items():
        lib.install(key, assets)
        lib.verify(key)
        print("已安装并校验", item["name"], flush=True)
        for name, sha in item["files"].items():
            files["models/" + name] = lib.models / name
            files["model_library/objects/" + sha] = lib.objects / sha
    rows = lib.list()["models"]
    require(len(rows) == len(doc["models"]) and all(
        row["profiles"] and row["installed"] == row["version"] and not row["download_bytes"]
        for row in rows), "预装模型或缓存不完整")
    with lib.connect() as db:
        require(lib.catalog(db) == doc and lib.active(db).keys() == doc["models"].keys()
                and not db.execute("SELECT 1 FROM pending").fetchone()
                and db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "数据库校验失败")
        db.execute("VACUUM")
    files["model_library/models.sqlite3"] = lib.db
    return {"stronghold_maa/" + name: path for name, path in files.items()}


def guide(version: str, doc: dict) -> str:
    models = doc["models"]
    count = sum(len(package_profiles(k, m["adapter"])) for k, m in models.items())
    entries = "\n".join(f"  · {item['name']}" for item in models.values())
    return f"""卫戍协议助手 {version} 测试版  |  含模型完整版  |  Windows 64 位  |  游戏 {GAME}

只下载这个 ZIP 就够了。已预装 {len(models)} 个模型包、{count} 个可选配置，首次使用无需联网下载模型。

1. 请完整解压到新的可写目录，例如 D:\\Games。不要在压缩包里运行，也不要覆盖旧版本。
2. 先双击「离线自检.bat」。通过后双击「启动桌面端控制台.bat」。
3. 打开「模型库」，在已安装模型旁点「选用」。单人和联机可以分别选模型。
4. 首次操作请核对设备、游戏模式和画面识别结果。联机时请先在游戏中选好难度和搜寻方式。
   遇到游戏限制提示请停止托管，按提示处理。仅使用 OCR 可以普通启动。
5. 默认使用兼容渲染。退出后可改用「启动桌面端控制台(硬件加速).bat」对照显示效果。

已安装的模型
{entries}

阿米娅和复奏为独立的 AlphaArk V4 模型。MetaV3 同一个包可选上限版或兜底版。
使用已安装的模型无需点击「检查更新」。程序和模型分别更新，GitHub 的按需版需要另行安装模型。
备份请同时保留 stronghold_maa/models 和 stronghold_maa/model_library，预设和记录请另行备份。
本版做了离线测试。程序未做代码签名，请核对来源。仅供个人学习交流，模型禁止商用。
使用前请阅读使用说明.md、NOTICE.md 和 模型许可 目录中的文件。
"""


def build(program: Path, assets: Path, notices: Path, out: Path) -> Path:
    version = (MAA / "VERSION").read_text("ascii").strip()
    require(program.with_suffix(".zip.sha256").read_text("utf8").split()
            == [digest(program), program.name], "按需便携包校验失败")
    raw = (assets / "catalog.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BOOTSTRAP_SHA256, "请使用本版本内置校验的公开目录")
    doc = parse_catalog(raw)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"StrongholdAI-V{version}-完整版-含模型-win64.zip"
    receipt = target.with_suffix(".zip.sha256")
    require(not target.exists() and not receipt.exists(), "请选择新的输出目录")
    prefix = f"StrongholdAI-V{version}-Full/"
    with tempfile.TemporaryDirectory(prefix="full-", dir=out) as tmp, zipfile.ZipFile(program) as src:
        tmp = Path(tmp)
        original = check_program(src, version)
        extra = stage(tmp / "stronghold_maa", assets, doc)
        extra.update({"模型许可/" + name: notices / name for name in ("LICENSE", "NOTICE.md")})
        extra["模型许可/catalog.json"] = assets / "catalog.json"
        extra["模型许可/build_full_portable.py"] = Path(__file__)
        require(not original.keys() & extra.keys() and "先读我.txt" not in original, "整合包文件冲突")
        text = guide(version, doc)
        docs = src.read(original.pop("使用说明.md")).decode("utf-8-sig").replace("\r\n", "\n")
        require("## 许可与源码" in docs, "原版缺少许可说明")
        text_md = "# " + text + "\n## 许可与源码" + docs.split("## 许可与源码", 1)[1]
        path = tmp / target.name
        with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as dst:
            for name, body in [("先读我.txt", text), ("使用说明.md", text_md)]:
                dst.writestr(prefix + name, body.replace("\n", "\r\n").encode("utf-8-sig"))
            for name, entry in original.items():
                with src.open(entry) as stream, dst.open(prefix + name, "w") as result:
                    shutil.copyfileobj(stream, result, 1024 * 1024)
            for name, file in sorted(extra.items()):
                dst.write(file, prefix + name)
        checksum = digest(path)
        path.rename(target)
        receipt.write_text(f"{checksum}  {target.name}\n", encoding="utf8", newline="\n")
    print(target.name, target.stat().st_size, checksum)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("program", "assets", "notices", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    build(**vars(parser.parse_args()))
