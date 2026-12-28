"""Offline installer helper. Run with the selected program's isolated Python.

A legacy release is only a read source. The upgrade builds a new sibling
from the audited portable file list and a small, pinned delta. Never scan,
copy or replace user configuration, extra models or debugging data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "assets"
NEW = "0.8.37"
OLD = "8.3.6.0"
TARGET = f"StrongholdAI-V{NEW}-OnDemand-Portable"
CATALOG_HASH = "666634508b7f6a06b5fcdec063098110649906f9c17d049803dd68d0cc394dc2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plain(path: Path) -> bool:
    return not getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def checked(root: Path, name: str, expected: str) -> Path:
    path = root / name
    require(path.is_file() and plain(path) and path.resolve().is_relative_to(root)
            and sha(path) == expected, f"文件缺失或已更改 {name}。请完整解压原版后重试。")
    return path


def validate_assets(index: dict) -> dict:
    require(index["assets"]["catalog.json"] == CATALOG_HASH, "离线目录版本错误。")
    for name, checksum in index["assets"].items():
        checked(SOURCE, name, checksum)
    return json.loads((SOURCE / "catalog.json").read_bytes())


def make_portable(root: Path, dest: Path, index: dict) -> None:
    checked(HERE, "upgrade.zip", index["upgrade"])
    require(shutil.disk_usage(dest).free > index["bytes"] + 1_100_000_000, "空间不足，请在程序所在磁盘预留 2.2 GB。")
    with zipfile.ZipFile(HERE / "upgrade.zip") as delta:
        names = set(delta.namelist())
        require(len(names) == len(delta.infolist()) and names == set(index["delta"]), "升级文件清单不匹配。")
        for name, digest in index["files"].items():
            rel = PurePosixPath(name)
            require(not rel.is_absolute() and ".." not in rel.parts and ":" not in name and "\\" not in name,
                    "程序文件名无效。")
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name in names:
                data = delta.read(name)
                require(hashlib.sha256(data).hexdigest() == digest, "升级文件校验失败。")
                with path.open("xb") as out:
                    out.write(data)
            else:
                source = root / name
                require(source.is_file() and plain(source) and source.resolve().is_relative_to(root),
                        f"原便携包缺少 {name}。请先完整解压 8.3.6.0。")
                with source.open("rb") as src, path.open("xb") as out:
                    shutil.copyfileobj(src, out, 512 * 1024)
                require(sha(path) == digest, f"原程序的 {name} 与公开版本不符，已停止。")


def install(root: Path, keys: list[str], doc: dict) -> None:
    maa = root / "stronghold_maa"
    for name in ("model_library", "models", "debug"):
        sub = maa / name
        require(not sub.is_symlink() and (not sub.exists() or plain(sub)), "目标模型库或运行目录存在链接，已停止。")
    sys.path[:0] = [str(maa), str(root / "stronghold_rl_ai")]
    from agent.model_catalog import ModelError, parse_catalog
    from agent.model_library import ModelLibrary

    require(parse_catalog((SOURCE / "catalog.json").read_bytes()) == doc, "模型目录已变化。")
    library = ModelLibrary(maa)
    try:
        # Check every selected target before activating the first model.
        with library.writing() as db, library._live_guard():
            previous = library.catalog(db)
            require(not previous or previous == doc or previous["sequence"] < doc["sequence"],
                    "已登记其他版本的目录，保留现有记录。请从作战台安装。")
            for key in keys:
                item = doc["models"][key]
                active = library.check_target(db, key, item)
                require(not active or active["version"] == item["version"],
                        f"{key} 已安装其他版本，保留现有版本。请从作战台切换。")
        for key in keys:
            library.install(key, SOURCE)
            library.verify(key)
    except ModelError as exc:
        raise ValueError(str(exc)) from exc


def run(root: Path, choices: str) -> str:
    index = json.loads((HERE / "integrity.json").read_bytes())
    require(root.is_absolute() and root.is_dir() and plain(root), "请选择程序根目录。")
    root = root.resolve()
    version = root / "stronghold_maa/VERSION"
    require(version.is_file() and (root / "stronghold_maa/models.on-demand").is_file(),
            "请选择含 runtime 和 stronghold_maa 的按需版目录。")
    current = version.read_text("ascii").strip()
    require(current in (OLD, NEW), "仅支持 8.3.6.0 和 0.8.37 按需版。")
    for name, checksum in index["required"][current].items():
        checked(root, name, checksum)
    doc = validate_assets(index)
    keys = list(dict.fromkeys(key for key in choices.split(",") if key))
    require(keys and all(k in doc["models"] for k in keys), "请至少选择一个有效模型。")
    if current == OLD:
        target = root.parent / TARGET
        require(not target.exists() and not target.is_symlink(),
                "旁边已有 0.8.37 目录，请改选该目录安装模型，旧版保持不变。")
        with tempfile.TemporaryDirectory(prefix="sh-r3-", dir=root.parent) as folder:
            staging = Path(folder) / "app"
            staging.mkdir()
            make_portable(root, staging, index)
            install(staging, keys, doc)
            require(not target.exists(), "新版目录已存在，已停止，原目录保留。")
            staging.rename(target)
    else:
        target = root
        install(target, keys, doc)
    return f"已安装并校验 {len(keys)} 个模型包。请在以下目录运行「启动桌面端控制台.bat」，从模型库点「选用」。  {target}"


if __name__ == "__main__":
    try:
        message = run(Path(sys.argv[1]), sys.argv[2])
        code = 0
    except Exception as error:
        message = str(error) if isinstance(error, (ValueError, OSError)) else f"安装异常（{type(error).__name__}）。请确认目录可写并关闭作战台。"
        code = 1
    (HERE / "result.txt").write_bytes(message[:780].replace("\r", " ").replace("\n", " ").encode("utf-16-le"))
    sys.exit(code)
