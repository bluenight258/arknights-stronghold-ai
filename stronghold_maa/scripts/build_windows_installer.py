"""Build separate per-user installers for audited full or on-demand desktop ZIPs."""

from __future__ import annotations

import argparse
import hashlib
import ntpath
import os
from pathlib import Path, PureWindowsPath
import shutil
import stat
import subprocess
import tempfile
import zipfile

if __package__:
    from . import build_portable_release as portable
    from .release_node import check_packaged_node
else:
    import build_portable_release as portable
    from release_node import check_packaged_node

VERSION = portable.FULL_EXPERIENCE_VERSION
SETUP_NAME = f"StrongholdAI-V{VERSION}-Setup-win64.exe"
ON_DEMAND_SETUP = f"StrongholdAI-V{VERSION}-OnDemand-Setup-win64.exe"
LIBRARY_REQUIRED = {
    "stronghold_maa/models.on-demand",
    "stronghold_maa/model_library.py",
    "stronghold_maa/ui/model_library.js",
    "stronghold_maa/ui/model_library.css",
    "stronghold_maa/VERSION",
    "stronghold_maa/ui/program_updates.js",
    "stronghold_maa/ui/program_updates.css",
    "stronghold_maa/agent/program_updates.py",
    "stronghold_maa/agent/model_store.py",
    "stronghold_maa/agent/model_library.py",
    "stronghold_maa/agent/model_catalog.py",
    "stronghold_maa/agent/model_adapters.py",
    "stronghold_maa/agent/model_registry.py",
    "stronghold_maa/agent/model_packages.py",
    "stronghold_maa/agent/model_upload.py",
    "stronghold_maa/agent/onnx_adapter.py",
}
REQUIRED = {
    "启动桌面端控制台.bat",
    "启动桌面端控制台(管理员·抓包推荐).bat",
    "离线自检.bat",
    "runtime/python/python.exe",
    "stronghold_maa/ui/assets/pl_halo_emblem.png",
    "stronghold_maa/agent/packet_ocr_review.py",
    "stronghold_maa/desktop_app.py",
    "LICENSE",
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reserved(path: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(path)
    return PureWindowsPath(path).is_reserved()


def payload_paths(zf: zipfile.ZipFile, *, on_demand: bool = False) -> tuple[list[str], list[str]]:
    """Avoid ambiguous Win32 paths, NSIS metacharacters and paths outside this version."""
    prefix = (portable.ON_DEMAND_DIR if on_demand else portable.FULL_EXPERIENCE_DIR) + "/"
    folders, files, seen = set(), [], set()
    for item in zf.infolist():
        # ZipInfo may have normalized a Windows separator or truncated a NUL.
        if (item.orig_filename != item.filename or not item.filename.startswith(prefix)
                or stat.S_ISLNK(item.external_attr >> 16)):
            raise ValueError(f"Invalid release entry: {item.filename!r}")
        name = item.filename[len(prefix):].removesuffix("/")
        parts = name.split("/")
        if (not name or name.casefold() in seen
                or any(ord(c) < 32 or c in '"$!%:*?<>|\\' for c in name)
                or any(not p or p.endswith((" ", ".")) or reserved(p) for p in parts)):
            raise ValueError(f"Unsupported path: {name!r}")
        if parts[0].casefold() in {"uninstall.exe", "stronghold.ico"}:
            raise ValueError("Installer file name already in use")
        lower = name.casefold()
        if (lower.startswith("stronghold_maa/model_library/") or lower.endswith((".shmodel", ".sqlite3"))
                or (on_demand and lower.startswith("stronghold_maa/models/"))):
            raise ValueError("Unexpected local model or database in installer")
        seen.add(lower)
        folders.update("/".join(parts[:i]) for i in range(1, len(parts)))
        if item.is_dir():
            folders.add(name)
        else:
            files.append(name)
    required = REQUIRED | LIBRARY_REQUIRED if on_demand else REQUIRED
    if not required.issubset(files):
        raise ValueError(f"Missing portable files: {sorted(required.difference(files))}")
    if not on_demand and "stronghold_maa/models.on-demand" in files:
        raise ValueError("On-demand marker in a full installer")
    if {n.casefold() for n in files}.intersection(n.casefold() for n in folders):
        raise ValueError("File used as a directory")
    check_packaged_node(zf, prefix, files)
    return sorted(files), sorted(folders, key=lambda s: (s.count("/"), s))


def prepare_payload(archive: Path, work: Path) -> None:
    from PIL import Image

    if archive.name not in (portable.FULL_EXPERIENCE_ZIP, portable.ON_DEMAND_ZIP):
        raise ValueError("Use a desktop portable ZIP for this release")
    on_demand = archive.name == portable.ON_DEMAND_ZIP
    package = portable.ON_DEMAND_DIR if on_demand else portable.FULL_EXPERIENCE_DIR
    checksum = archive.with_name(archive.name + ".sha256").read_text("utf-8").split()
    if checksum != [digest(archive), archive.name]:
        raise ValueError("Portable checksum mismatch")
    portable.audit_release_zip(archive, package, allow_desktop=True)
    payload = work / "payload"
    payload.mkdir()
    with zipfile.ZipFile(archive) as zf:
        files, folders = payload_paths(zf, on_demand=on_demand)
        size = sum(i.file_size for i in zf.infolist())
        for name in files:
            target = payload / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(f"{package}/{name}") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)

    with Image.open(payload / "stronghold_maa/ui/assets/pl_halo_emblem.png") as emblem:
        emblem.save(work / "stronghold.ico", format="ICO", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])

    # Generate both lists from the same manifest. Uninstall only the shipped files.
    install, uninstall = [], []
    for directory in folders:
        install.append(f'CreateDirectory "$INSTDIR\\{PureWindowsPath(directory)}"')
    current = None
    for name in files:
        path = PureWindowsPath(name)
        if path.parent != current:
            current = path.parent
            directory = "" if current == PureWindowsPath() else "\\" + str(current)
            install.append(f'SetOutPath "$INSTDIR{directory}"')
        install.append(f'File "payload\\{path}"')
        uninstall.append(f'Delete "$INSTDIR\\{path}"')
    for directory in reversed(folders):
        uninstall.append(f'RMDir "$INSTDIR\\{PureWindowsPath(directory)}"')
    meta = [
        f'!define VERSION "{VERSION}"',
        f'!define WIN_VERSION "{VERSION + ".0" * (3 - VERSION.count("."))}"',
        f'!define INSTALL_KB {(size + 1023) // 1024}',
        f'!define MAX_ROOT {min(74, 255 - max(map(len, files)))}',
    ]
    if on_demand:
        meta.append("!define ON_DEMAND")
    for name, lines in [("metadata", meta), ("install", install), ("uninstall", uninstall)]:
        (work / f"{name}.nsh").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def build_installer(archive: Path, compiler: Path) -> Path:
    if os.name != "nt" or not compiler.is_file():
        raise RuntimeError("Use NSIS 3 on Windows")
    target = archive.with_name(ON_DEMAND_SETUP if archive.name == portable.ON_DEMAND_ZIP else SETUP_NAME)
    checksum = target.with_name(target.name + ".sha256")
    if target.exists() or checksum.exists():
        raise FileExistsError("Choose a clean output folder")
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix="setup-") as tmp:
        work = Path(tmp)
        prepare_payload(archive, work)
        shutil.copyfile(Path(__file__).with_name("windows_installer.nsi"), work / "setup.nsi")
        env = os.environ.copy()
        if (compiler.parent / "Stubs").is_dir():
            env["NSISDIR"] = str(compiler.parent)
        subprocess.run([compiler, "/V3", "/INPUTCHARSET", "UTF8", "setup.nsi"],
                       cwd=work, check=True, env=env)
        setup = work / "StrongholdMAA.exe"
        checksum_text = f"{digest(setup)}  {target.name}\n"
        setup.rename(target)
        checksum.write_text(checksum_text, encoding="utf-8", newline="\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--makensis", type=Path, default=shutil.which("makensis.exe"))
    args = parser.parse_args()
    if not args.makensis:
        parser.error("Pass the path to NSIS 3 with --makensis")
    print(build_installer(args.archive.resolve(), args.makensis.resolve()))


if __name__ == "__main__":
    main()
