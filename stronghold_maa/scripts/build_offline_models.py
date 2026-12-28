"""Create the 0.8.37 user-level offline installer from public release files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from install_offline_models import CATALOG_HASH, NEW, OLD, TARGET, require, sha


HERE = Path(__file__).resolve().parent
PREVIOUS_HASH = "cb27e1cb21dc35e7d191efa5821f2dc8f22d51a865f5551b895f51fd993f8282"
EXE = f"StrongholdAI-V{NEW}-Models-R3-Setup-win64.exe"
PACKAGE = f"StrongholdAI-V{NEW}-Offline-Models-R3-win64.zip"
HELPERS = ("build_offline_models.py", "install_offline_models.py", "offline_models.nsi")
DELTA = {
    "使用说明.md", "启动桌面端控制台(硬件加速).bat", "启动桌面端控制台(花屏兼容).bat",
    "stronghold_maa/VERSION", "stronghold_maa/web_ui.py", "stronghold_maa/desktop_app.py",
    *("stronghold_maa/agent/" + name + ".py" for name in (
        "alphaark_policy", "alphaark_runtime", "coop_support", "model_adapters", "model_catalog",
        "model_library", "model_registry", "program_updates", "main")),
    *("stronghold_maa/ui/" + name + ".js" for name in ("console", "models", "program_updates", "state")),
}
GUIDE = """卫戍协议助手 0.8.37 测试版  |  R3 离线模型安装
Windows 64 位，适用游戏 2.8.01

1. 先停止托管并退出作战台。把本 ZIP 完整解压到单独的新目录，双击文件名含 Models-R3-Setup 的 EXE。
2. 选择主程序目录。正确目录能直接看到 runtime、stronghold_maa 和「启动桌面端控制台.bat」。
   已有 8.3.6.0 按需版时，在旁边生成 StrongholdAI-V0.8.37-OnDemand-Portable。预留 2.2 GB。旧版的模型、预设和记录留在原目录，新目录只带本次勾选的模型。
   已有 0.8.37 按需版时，直接给这一版安装模型。要补装其他模型，再次运行安装器，指向 0.8.37 目录。
3. 默认勾选全部 9 个包，可以只勾阿米娅或复奏。等待校验完成后进入 0.8.37 目录，运行「离线自检.bat」和「启动桌面端控制台.bat」。
4. 打开「模型库」点「选用」，单人和联机可以分别选。已安装的模型可以离线使用。

阿米娅 S62 IT64 和复奏 S54 IT24 是两套独立的 AlphaArk V4 模型，分别推荐阿米娅 / 重点监护和复奏 / 私募基金。换策略时保留当前模型。
原 MetaV3 安装一次可选上限版和 V6.1 兜底版。全量安装共 10 个配置，不含 Tiny。
作战台默认兼容渲染。可退出后改用「启动桌面端控制台(花屏兼容).bat」或「启动桌面端控制台(硬件加速).bat」。
程序未签名。请核对来源和 SHA-256。仅供个人学习交流，禁止商用。请阅读随附许可与声明。

主程序 https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v0.8.37-2.8.01
模型库 https://github.com/bluenight258/arknights-stronghold-models/releases/tag/models-v0.8.37-2.8.01-r3
共用引擎源码和声明 https://github.com/bluenight258/arknights-stronghold-models/releases/download/models-v8.3.5.4-2.8.01-r2/sources-and-notices.zip
"""


def inventory(archive: Path, version: str) -> dict:
    files = {}
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            top, _, name = info.filename.partition("/")
            require(top == f"StrongholdAI-V{version}-OnDemand-Portable" and name and name not in files,
                    "程序包目录不匹配")
            require(not name.startswith(("stronghold_maa/models/", "stronghold_maa/model_library/",
                                         "stronghold_maa/debug/")), "程序包含非发布文件")
            with z.open(info) as src:
                files[name] = hashlib.file_digest(src, "sha256").hexdigest()
        require(z.read(f"StrongholdAI-V{version}-OnDemand-Portable/stronghold_maa/VERSION").strip()
                == version.encode(), "版本文件不匹配")
    return files


def prepare(previous: Path, program: Path, assets: Path, work: Path) -> None:
    require(sha(previous) == PREVIOUS_HASH, "旧程序不匹配")
    require(program.with_name(program.name + ".sha256").read_text("utf8").split()
            == [sha(program), program.name], "新程序校验失败")
    old = inventory(previous, OLD)
    files = inventory(program, NEW)
    changed = {name for name, digest in files.items() if old.get(name) != digest}
    require(not old.keys() - files.keys() and changed <= DELTA, "程序差异超出允许范围")
    with zipfile.ZipFile(program) as z, zipfile.ZipFile(work / "upgrade.zip", "w", zipfile.ZIP_DEFLATED) as delta:
        for name in sorted(changed):
            delta.writestr(name, z.read(f"{TARGET}/{name}"))
        size = sum(info.file_size for info in z.infolist())
    names = {"runtime/python/python.exe", "stronghold_maa/models.on-demand", "stronghold_maa/VERSION"}
    names.update(n for n in files if n.startswith("stronghold_maa/agent/") and n.endswith(".py"))
    required = {v: {n: data[n] for n in sorted(names)} for v, data in ((OLD, old), (NEW, files))}
    doc = (assets / "catalog.json").read_bytes()
    require(hashlib.sha256(doc).hexdigest() == CATALOG_HASH, "离线目录不匹配")
    hashes = {name: part["sha256"] for name, part in json.loads(doc)["parts"].items()}
    hashes["catalog.json"] = CATALOG_HASH
    sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    require((assets / "SHA256SUMS").read_bytes() == sums.encode("utf8"), "离线组件校验清单不匹配")
    hashes["SHA256SUMS"] = hashlib.sha256(sums.encode()).hexdigest()
    (work / "assets").mkdir()
    for name, digest in hashes.items():
        dest = work / "assets" / name
        shutil.copyfile(assets / name, dest)
        require(sha(dest) == digest, "离线组件未通过校验 " + name)
    index = dict(files=files, delta=sorted(changed), bytes=size, upgrade=sha(work / "upgrade.zip"),
                 assets=hashes, required=required)
    (work / "integrity.json").write_text(json.dumps(index, ensure_ascii=False, sort_keys=True), encoding="utf8")
    for name in HELPERS:
        shutil.copyfile(HERE / name, work / name)
    print(f"已校验 {len(files)} 个程序文件，封装 {len(changed)} 个变更和 {len(hashes)} 个离线文件。")


def build(previous: Path, program: Path, assets: Path, out: Path, makensis: Path,
          notices: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    final = out / PACKAGE
    require(not final.exists() and not (out / (PACKAGE + ".sha256")).exists(), "请选择空的输出位置")
    with tempfile.TemporaryDirectory(dir=out, prefix="offline-") as folder:
        work = Path(folder)
        prepare(previous, program, assets, work)
        env = os.environ.copy()
        if (makensis.parent / "Stubs").is_dir():
            env["NSISDIR"] = str(makensis.parent.resolve())
        subprocess.run([makensis.resolve(), "/V3", "/INPUTCHARSET", "UTF8", "offline_models.nsi"],
                       cwd=work, env=env, check=True)
        digest = sha(work / EXE)
        with zipfile.ZipFile(work / PACKAGE, "w", zipfile.ZIP_STORED) as z:
            z.write(work / EXE, EXE)
            z.writestr(EXE + ".sha256", f"{digest}  {EXE}\n")
            z.writestr("先读我.txt", GUIDE.replace("\n", "\r\n").encode("utf-8-sig"))
            for name in HELPERS:
                z.write(work / name, "source/" + name)
            for name in ("LICENSE", "NOTICE.md"):
                z.write(notices / name, "models/" + name)
                z.write(HERE.parents[1] / name, "program/" + name)
        (work / PACKAGE).rename(final)
    checksum = sha(final)
    (out / (PACKAGE + ".sha256")).write_text(f"{checksum}  {PACKAGE}\n", encoding="utf8", newline="\n")
    print(final.name, final.stat().st_size, checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "program", "assets", "out", "makensis", "notices"):
        cli.add_argument("--" + arg, type=Path, required=True)
    build(**vars(cli.parse_args()))
