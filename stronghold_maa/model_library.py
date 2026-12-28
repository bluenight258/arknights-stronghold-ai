"""Command line interface for the model library shared with the workbench."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "stronghold_rl_ai"))
sys.path.insert(0, str(ROOT))

from agent.model_catalog import PLAY_MODES  # noqa: E402
from agent.model_library import ModelLibrary  # noqa: E402
from agent.model_packages import check_package, pack_onnx  # noqa: E402


def selfcheck(library: ModelLibrary) -> str:
    """Check a fresh on-demand installation without opening a device or network."""
    import onnxruntime as ort
    from web_ui import StrongholdWebController

    for name in ("ui/index.html", "ui/model_library.js", "ui/model_library.css",
                 "VERSION", "ui/program_updates.js", "ui/program_updates.css",
                 "resource/base/model/ocr/det.onnx", "resource/base/model/ocr/rec.onnx",
                 "resource/base/model/ocr/keys.txt", "resource/base/pipeline/stronghold.json"):
        path = library.root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"缺少工作台文件 {name}")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise ValueError("ONNX Runtime 缺少 CPU 推理支持")
    library.recover_before_start()
    entries = library.list()["models"]
    managed = [row for row in entries if row["versions"]]
    for row in managed:
        print(library.verify(row["id"]))
    ctrl = StrongholdWebController(library.root)
    available = {item["id"] for item in ctrl.list_available_models() + ctrl.list_coop_models()}
    for row in managed:
        for profile in row["profiles"]:
            if profile["id"] not in available:
                raise ValueError(f"工作台未能加载 {profile['id']}")
    if not available:
        return "工作台与 OCR 文件就绪。尚未安装决策模型，请打开模型库选择，或使用单人规则脚本。"
    return f"工作台与 OCR 文件就绪。已校验 {len(managed)} 个登记模型包，可选配置 {len(available)} 个。"


def main():
    parser = argparse.ArgumentParser(description="卫戍协议 · 模型库")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="查看缓存目录、安装状态与历史版本")
    actions.add_parser("sync", help="从公开模型库更新目录")
    actions.add_parser("selfcheck", help="离线检查工作台、OCR 文件与已登记的模型")
    install = actions.add_parser("install", help="按需安装或登记原有模型")
    install.add_argument("id")
    install.add_argument("--from-dir", type=Path, help="仅使用该目录的 catalog.json 和 ZIP")
    use = actions.add_parser("use", help="离线切换至已安装过的版本")
    use.add_argument("id")
    use.add_argument("version")
    actions.add_parser("verify", help="校验当前版本").add_argument("id")
    actions.add_parser("community-list", help="查看已缓存社区模型与本机复用/安装状态")
    actions.add_parser("community-install", help="零重复复用或安装指定社区权重包").add_argument("id")
    actions.add_parser("community-verify", help="复验已安装的社区权重包完整性").add_argument("id")
    local = actions.add_parser("import-onnx", help="导入可信本地通用 ONNX 与同名配套网络")
    pack = actions.add_parser("pack-onnx", help="检查并导出独立的 .shmodel 模型包")
    for sub in (local, pack):
        sub.add_argument("path", type=Path)
        sub.add_argument("--id", required=True)
        sub.add_argument("--version", required=True)
        sub.add_argument("--name", default="")
        sub.add_argument("--play-mode", choices=PLAY_MODES, default="both", help="both 通用，solo 单人，coop 联机")
    pack.add_argument("output", type=Path)
    pack.add_argument("--description", default="")
    pack.add_argument("--author", default="")
    for cmd, help_text in (("check-package", "离线校验可信模型包并试运行，不安装"),
                           ("import-package", "安装本机的可信 .shmodel 模型包")):
        sub = actions.add_parser(cmd, help=help_text)
        sub.add_argument("path", type=Path)
        sub.add_argument("--sha256", default="", help="与作者提供的整包 SHA-256 比对")
    args = parser.parse_args()
    library = ModelLibrary(ROOT)
    try:
        if args.action == "list":
            print(json.dumps(library.list(), ensure_ascii=False, indent=2))
        elif args.action == "selfcheck":
            print(selfcheck(library))
        elif args.action == "sync":
            print(library.sync())
        elif args.action == "install":
            print(library.install(args.id, args.from_dir, print))
        elif args.action == "use":
            print(library.use(args.id, args.version))
        elif args.action == "verify":
            print(library.verify(args.id))
        elif args.action == "community-list":
            print(json.dumps(library.community_list(), ensure_ascii=False, indent=2))
        elif args.action == "community-install":
            print(library.community_install(args.id, print))
        elif args.action == "community-verify":
            print(library.community_verify(args.id))
        elif args.action == "pack-onnx":
            checksum = pack_onnx(args.path, args.output, args.id, args.version, args.name,
                                 args.description, args.author, args.play_mode)
            print(f"{checksum}  {args.output.name}")
        elif args.action == "check-package":
            print(json.dumps(check_package(args.path, args.sha256), ensure_ascii=False, indent=2))
        elif args.action == "import-package":
            print(library.import_package(args.path, args.sha256))
        else:
            print(library.import_onnx(args.path, args.id, args.version, args.name, args.play_mode))
    except (ValueError, OSError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"模型库操作失败 · {exc}\n")


if __name__ == "__main__":
    main()
