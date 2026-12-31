"""Build the featured portable edition from verified public files only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

if __package__:
    from . import build_full_portable as full, build_portable_release as portable, featured_uabq, release_check
else:
    import build_full_portable as full
    import build_portable_release as portable
    import featured_uabq
    import release_check

from agent.build_identity import stamp_build
from agent.gpu_assets import UABQ_TEMPLATES
from agent.model_catalog import digest, require


INVENTORY = "模型许可/预装模型校验.json"
MARKER = "stronghold_maa/models.preinstalled"
GRAPHS = {f"stronghold_maa/agent/uabq_graphs/{name}.json": sha for name, sha in UABQ_TEMPLATES.items()}

# The 0.8.41 supply archive has two hardcoded version labels. Accept only those
# exact originals for conversion, and always verify the final pinned bytes.
_OLD_LABELS = {
    "runtime/check_apupai.py": (
        "ad48d6208e2ad6a566dff2e155d83d136dd9e170ea297d1693d9bf625f3671af",
        '    print("啊噗噜派 0.6  |  0.8.41 含模型完整版',
        '    version = (ROOT / "stronghold_maa" / "VERSION").read_text(encoding="utf-8-sig").strip()\n'
        '    print(f"啊噗噜派 0.6  |  {version} 含模型完整版',
    ),
    "模型许可/附加模型说明.md": (
        "80d309dcae7cc70c4665cf9c8f84638cd73bc38afe919261cbdb7bb02b879797",
        "0.8.41 的预装资源",
        "本版预装资源",
    ),
}


def read_pins() -> dict[str, str]:
    return json.loads(Path(__file__).with_name("featured_files.json").read_bytes())


def stage_models(archive: zipfile.ZipFile, stage: Path, pins: dict[str, str]) -> None:
    """Accept a clean supply ZIP or a previous full build. Only copy pinned paths."""
    expected = {name.casefold(): name for name in pins}
    require(len(expected) == len(pins), "预装资源清单中有重名项")
    selected = {}
    roots = set()
    for entry in archive.infolist():
        top, _, name = entry.filename.partition("/")
        if name.casefold() not in expected:
            continue
        roots.add(top)
        path = PurePosixPath(name)
        require(top not in ("", ".", "..") and expected[name.casefold()] == name
                and not path.is_absolute() and ".." not in path.parts and path.as_posix() == name
                and "\\" not in name and ":" not in name and entry.external_attr >> 28 != 10
                and name not in selected and not (stage / name).exists(),
                f"资源路径不规范、重名或与主程序冲突 {name}")
        selected[name] = entry
    require(len(roots) == 1 and selected.keys() == pins.keys(), "须提供同一发行包的完整预装资源")
    for name, entry in selected.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if name in _OLD_LABELS:
            legacy, old, new = _OLD_LABELS[name]
            if digest(target) == legacy:
                raw = target.read_bytes()
                require(raw.count(old.encode()) == 1, f"版本标签与原包不符 {name}")
                target.write_bytes(raw.replace(old.encode(), new.encode()))
        if name in featured_uabq.ORIGINAL and digest(target) == featured_uabq.ORIGINAL[name]:
            target.write_bytes(featured_uabq.enable_gpu(name, target.read_bytes()))
        require(digest(target) == pins[name], f"预装资源校验失败 {name}")


def stage_graphs(stage: Path) -> None:
    """Only the featured edition ships the verified 0.6 graph templates."""
    for name, sha in GRAPHS.items():
        raw = (full.MAA.parent / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == sha, f"计算图模板校验失败 {name}")
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as dst:
            dst.write(raw)


def verify_files(path: Path, pins: dict[str, str]) -> None:
    """The model self-check also covers OCR, the GPU runtime and the base program's engine."""
    prefix = portable.FULL_EXPERIENCE_DIR + "/"
    with zipfile.ZipFile(path) as archive:
        def read(name):
            return archive.read(prefix + name)

        raw = read(INVENTORY)
        require(hashlib.sha256(raw).hexdigest() == pins[INVENTORY], "预装资源清单不符")
        expected = json.loads(raw)
        require(all(name not in pins or sha == pins[name] for name, sha in expected.items()),
                "预装资源清单相互矛盾")
        for name, sha in (expected | pins | GRAPHS).items():
            require(hashlib.sha256(read(name)).hexdigest() == sha, f"发行包文件不符 {name}")
        require(read(MARKER).strip() == b"1" and read("60个策略技能表.md").replace(b"\r\n", b"\n")
                == (full.MAA / "docs/策略技能表.md").read_bytes().replace(b"\r\n", b"\n"), "预装标记或技能表不符")


def guide(version: str) -> str:
    return f"""卫戍助手 {version} · Windows x64 含模型完整版

首次使用

1. 完整解压到新的可写目录，保留旧版和预设。先运行「模型自检.cmd」，可离线验证预装文件及啊噗噜派 0.6 和 0.7（实验版）的经济与摆位推理，无需连接设备。主动更新模型后，旧版出厂校验可能提示文件已更改。
2. 双击「启动桌面端控制台.bat」，选择模拟器并做画面自检。抓包驱动不随包安装。如需提升权限，请用管理员启动入口。先演练再托管。
3. 打开「对局设置」选择托管模型和策略。策略标签标明点击、滑动或被动等类型。目标和使用条件见「60个策略技能表.md」。

托管设置

- 「思考档位」滑条有自动、快速、均衡、深入四档。AlphaArk 0.4.0 支持原生试打和搜索，联机剩余时间不足时跳过搜索。
- 默认使用全量 OCR，可在设置中开启 AI 辅助识图。
- 「回执超时按影子继续」会在当前休整回合临时推演，收到新回执后对账。「卡住自动重启实机」会在持续无进展时重启托管进程。两项均可关闭。

联机自动表情

在作战台左下角点「自动表情」，为开场、战斗胜利和战斗失利分别选择关闭或 1 到 6 号，点「保存设置」。编号对应游戏「交流」当前页的六个位置。默认全部关闭，仅在联机自动托管时发送。

提示「偏好不可用」时，点开查看原因。遇到权限不足，先完全退出，再用保存设置时的 Windows 账户和启动方式打开。请保留原设置文件。权限恢复后作战台会重新读取。

查看模拟成绩

打开「榜单」，默认显示「工作台可用」。整套按本机能选的基础模型原配权重排名，固定开局单列。安装或更新模型后点「刷新榜单」。切到「历史全榜」，勾选「只看本次补测」可看实验快照。点模型名查看逐局分数和新种子复测。建议在同一张敌人数值表内比较。

预装模型

- 预装 6 套正式模型，分别为 AlphaArk 0.4.0、MetaV3 Split D2、幻雨之秋、叙拉古 V23、维多利亚 V1 和啊噗噜派 0.6。
- 另附啊噗噜派 0.7（实验版），使用独立经济网，复用 0.6 的摆位网和数据。
- 「战斗建议」固定由啊噗噜派 0.6 给出最多三条可执行建议。「决策顺序」显示实际托管模型的选择。建议不会更换托管模型。
- 使用前请阅读「模型许可」中的许可、署名和来源。各权重沿用各自的使用条件。更新程序或模型前请先结束托管。

如果卖出后手动调整过阵容，可点「强制继续」复核。收到可以核对的本人新库存后，已失效的卖出请求会作废，当回合暂停自动卖人。库存不全或互相矛盾时仍会等待，不会重卖原槽位。
"""


def build(program: Path, models: Path, out: Path) -> Path:
    version = portable.FULL_EXPERIENCE_VERSION
    require(program.with_suffix(".zip.sha256").read_text("utf8").split()
            == [digest(program), program.name], "按需便携包校验失败")
    head = release_check.require_sources()
    release_check.verify_archive(program, head)
    portable.audit_release_zip(program, portable.ON_DEMAND_DIR, allow_desktop=True)
    out.mkdir(parents=True, exist_ok=True)
    target = out / portable.FULL_EXPERIENCE_ZIP
    receipt = target.with_suffix(".zip.sha256")
    require(not target.exists() and not receipt.exists(), "请选择新的输出目录")
    pins = read_pins()
    with tempfile.TemporaryDirectory(prefix="full-", dir=out) as folder:
        tmp = Path(folder)
        stage = tmp / portable.FULL_EXPERIENCE_DIR
        with zipfile.ZipFile(program) as source:
            files = full.check_program(source, version)
            require(MARKER not in files and "先读我.txt" not in files, "需要空白按需版")
            docs = source.read(files.pop("使用说明.md")).decode("utf-8-sig").replace("\r\n", "\n")
            require("## 许可与源码" in docs, "原版缺少许可说明")
            for name, entry in files.items():
                file = stage / name
                file.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as src, file.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
        with zipfile.ZipFile(models) as source:
            stage_models(source, stage, pins)
        stage_graphs(stage)
        (stage / MARKER).write_bytes(b"1\n")
        text = guide(version)
        (stage / "先读我.txt").write_text(text, encoding="utf-8-sig", newline="\r\n")
        text += "\n## 许可与源码" + docs.split("## 许可与源码", 1)[1]
        (stage / "使用说明.md").write_text("# " + text, encoding="utf8", newline="\n")
        stamp_build(stage / "stronghold_maa", full.MAA)
        path = tmp / target.name
        _, checksum = portable._pack_zip_and_sha256(tmp, path, portable.FULL_EXPERIENCE_DIR)
        portable.audit_release_zip(path, portable.FULL_EXPERIENCE_DIR, allow_desktop=True)
        release_check.verify_archive(path, head)
        verify_files(path, pins)
        release_check.require_sources(expected=head)
        path.rename(target)
        path.with_suffix(".zip.sha256").rename(receipt)
    print(target.name, target.stat().st_size, checksum)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--program", "--models", "--out"):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    build(args.program, args.models, args.out)
