"""
===============================================================================
卫戍协议单人实机便携版构建与隐私安全审计脚本（build_portable_release.py）
===============================================================================
职责：
  1. 以严格白名单拷贝单人实机最小运行闭包（stronghold_maa + stronghold_rl_ai 切片
     + nana_placement 切片 + live_log_visualizer + PP-OCRv4 + 干员头像 + 模型库）；
  2. 从当前 Python 解释器组装脱敏精简版便携 Python 运行时（仅含 9 个必需运行时包，
     不含 PySide6/Scripts/Doc/测试/缓存），并通过 python314._pth 彻底隔离宿主机环境；
  3. 仅在临时 staging 副本上执行去联机、默认模型回退修正与彻底匿名脱敏，绝不改动原工作区；
  4. 生成中文一键启动脚本与匿名使用说明，规范化时间戳打包为单顶层目录 .zip 与 .sha256；
  5. 对生成的 .zip 执行全量文件名、文本、元数据与 ONNX 二进制隐私审计。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Callable


PACKAGE_DIR_NAME = "StrongholdAI-Solo-Portable"
DEFAULT_ZIP_NAME = "StrongholdAI-Solo-Portable-win64.zip"
ALPHAARK_DIR = "StrongholdAI-AlphaArk"
ALPHAARK_ZIP = "StrongholdAI-AlphaArk-{aa_econ}-win64.zip"
COMPLETE_DIR = "StrongholdAI-V8.2-AlphaArk-Portable"
COMPLETE_ZIP = "StrongholdAI-V8.2-AlphaArk-Portable-win64.zip"
FULL_EXPERIENCE_VERSION = (Path(__file__).resolve().parents[1] / "VERSION").read_text("ascii").strip()
if not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){2,3}", FULL_EXPERIENCE_VERSION):
    raise ValueError("VERSION 需要三段或四段数字")
FULL_EXPERIENCE_DIR = f"StrongholdAI-V{FULL_EXPERIENCE_VERSION}-FullExperience-Portable"
FULL_EXPERIENCE_ZIP = f"{FULL_EXPERIENCE_DIR}-win64.zip"
ON_DEMAND_DIR = f"StrongholdAI-V{FULL_EXPERIENCE_VERSION}-OnDemand-Portable"
ON_DEMAND_ZIP = f"{ON_DEMAND_DIR}-win64.zip"
NEUTRAL_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

# 精确运行时第三方包闭包（通过 AST 静态扫描验证，基础便携版零 PyTorch / 零 PySide6）
RUNTIME_DIST_NAMES: tuple[str, ...] = (
    "MaaFw",
    "MaaAgentBinary",
    "StrEnum",
    "onnxruntime",
    "flatbuffers",
    "protobuf",
    "packaging",
    "opencv-python-headless",
    "numpy",
)

# 全内容桌面体验版额外内置的完整 Qt 桌面端与透明悬浮窗运行时包
PYSIDE6_RUNTIME_DIST_NAMES: tuple[str, ...] = (
    "PySide6",
    "PySide6-Essentials",
    "PySide6-Addons",
    "shiboken6",
)

PYSIDE6_SKIP_DIRS: frozenset[str] = frozenset({
    "include",
    "metatypes",
    "typesystems",
    "doc",
    "docs",
    "examples",
    "scripts",
})

PYSIDE6_SKIP_EXES: frozenset[str] = frozenset({
    "designer.exe",
    "assistant.exe",
    "linguist.exe",
    "lrelease.exe",
    "lupdate.exe",
    "qmllint.exe",
    "qmlformat.exe",
    "qmlimportscanner.exe",
    "qmlls.exe",
    "qmltyperegistrar.exe",
    "qsb.exe",
    "rcc.exe",
    "uic.exe",
    "balsam.exe",
    "balsamui.exe",
    "svgtoqml.exe",
})

RL_RUNTIME_FILES: tuple[str, ...] = (
    "env.py",
    "combat_sim.py",
    "facing_policy.py",
    "recruitment.py",
    "item_policy.py",
    "item_head.py",
    "rule_policy.py",
    "teacher.py",
    "pivot_policy.py",
    "astra_rules.py",
    "astra_placement.py",
)

NANA_RUNTIME_FILES: tuple[str, ...] = (
    "__init__.py",
    "full_rule_agent.py",
    "placer.py",
    "adapter.py",
)

MAA_ROOT_FILES: tuple[str, ...] = (
    "VERSION",
    "web_ui.py",
    "model_library.py",
    "run_live.py",
    "interface.json",
    "requirements.txt",
)

STRONGHOLD_PROTO_RUNTIME_FILES: tuple[str, ...] = (
    "char-names.zh_CN.json",
    "chess-id-map.zh_CN.json",
    "covenants.zh_CN.json",
    "enemy-effects.json",
    "enemy-names.zh_CN.json",
    "item-effects.json",
    "skill-info.zh_CN.json",
)

PYTHON_ROOT_FILES: tuple[str, ...] = (
    "python.exe",
    "pythonw.exe",
    "python3.dll",
    "python314.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "LICENSE.txt",
)

PYTHON_LIB_EXCLUDE_DIRS: frozenset[str] = frozenset({
    "site-packages",
    "__pycache__",
    "test",
    "tests",
    "idlelib",
    "tkinter",
    "turtledemo",
    "ensurepip",
    "venv",
    "lib2to3",
    "pydoc_data",
})

DIST_INFO_SKIP_FILES: frozenset[str] = frozenset({
    "direct_url.json",
    "INSTALLER",
    "REQUESTED",
    "RECORD",
})

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

# 隐私审计红线（绝不允许出现在最终压缩包中）
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/.git/",
    "/.agents/",
    "/__pycache__/",
    ".pyc",
    "model_source.local",
    "sync_model_from_5090",
    "/models/coop/",
    "/staging_",
    "_backup_",
    "roi_overrides.json",
    "custom_presets.json",
    "agent_live.log",
    "ai_memory_state.json",
    "__install__.json",
    "direct_url.json",
    "/scripts/",
    "/.env",
    ".key",
    ".pem",
    "id_rsa",
    "id_ed25519",
    "desktop_app.py",
)

FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("owner_cn_name", re.compile("蓝夜")),
    ("owner_workspace_dir", re.compile("一堆代码|欧耶耶|何忆卫")),
    ("github_user_or_repo", re.compile(r"bluenight|arknights-stronghold-ai|github\.com/bluenight", re.I)),
    ("private_gpu_host", re.compile(r"(?<![0-9a-fA-F])5090(?![0-9a-fA-F])")),
    ("private_tailscale_ip", re.compile(r"100\.73\.|tailscale|127\.0\.0\.1:7897", re.I)),
    (
        "local_windows_abs_path",
        re.compile(
            r"(?<![a-zA-Z])C:[\\/]+Users[\\/]+(?![\\/]|(?:Administrator|runneradmin|username)\b)"
            r"|(?<![a-zA-Z])D:[\\/]+stronghold_rl_ai"
            r"|(?<![a-zA-Z])E:[\\/]+"
            r"|pythoncore-3\.14",
            re.I,
        ),
    ),
    ("private_sync_config", re.compile(r"model_source\.local|sync_model_from_5090", re.I)),
)

PROJECT_ONLY_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("project_third_party_ref", re.compile(r"third_party", re.I)),
)

FORBIDDEN_ONNX_BYTES: tuple[bytes, ...] = (
    "蓝夜".encode("utf-8"),
    "一堆代码".encode("utf-8"),
    b"bluenight",
    b"C:\\Users\\",
    b"D:\\stronghold",
    b"5090",
)

TEXT_AUDIT_EXTS: frozenset[str] = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".html", ".css", ".json", ".txt", ".md",
    ".bat", ".cmd", ".ps1", ".pth", ".cfg", ".ini", ".toml", ".yaml", ".yml",
    ".c", ".h", ".ts", ".vue",
})


def _is_log_file(path: Path | str) -> bool:
    name = path.name if isinstance(path, Path) else Path(path).name
    return name.lower().endswith(".log")


def _copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"缺少必需源文件：{src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree_filtered(
    src_dir: Path,
    dst_dir: Path,
    *,
    skip_dir: Callable[[Path], bool] | None = None,
    skip_file: Callable[[Path], bool] | None = None,
) -> int:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"缺少必需源目录：{src_dir}")
    count = 0
    for item in sorted(src_dir.rglob("*")):
        rel = item.relative_to(src_dir)
        if item.is_dir():
            continue
        if skip_dir is not None:
            # 逐级检查任意父目录是否命中过滤规则
            blocked = False
            cur = src_dir
            for part in rel.parts[:-1]:
                cur = cur / part
                if skip_dir(cur):
                    blocked = True
                    break
            if blocked:
                continue
        if skip_file is not None and skip_file(item):
            continue
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dst)
        count += 1
    return count


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"脱敏/改写断言失败 [{label}]：预期命中 1 次，实际命中 {cnt} 次")
    return text.replace(old, new, 1)


def _replace_at_least(text: str, old: str, new: str, min_count: int, label: str) -> str:
    cnt = text.count(old)
    if cnt < min_count:
        raise RuntimeError(f"脱敏/改写断言失败 [{label}]：预期至少命中 {min_count} 次，实际命中 {cnt} 次")
    return text.replace(old, new)


# Only the pinned v0.2.8 tables may enter an explicitly requested private trial.
_NODE_TABLES = (
    "attribution-rules", "chess-id-map.zh_CN", "covenants.zh_CN", "enemy-pool",
    "item-effects", "routes", "skill-info.zh_CN",
)
_LOCAL_NODE_FILES = (
    "dist/sidecar.cjs", "bin/ak-cap.exe", "package.json", "LICENSE", "NOTICE.md", "README.md",
    *(f"data/{name}.json" for name in (
        *_NODE_TABLES, "bosses.zh_CN", "char-names.zh_CN", "effect-info.zh_CN",
        "enemy-names.zh_CN", "mode-enemies", "versions",
    )),
    *(f"data/versions/V3_1/{name}.json" for name in _NODE_TABLES),
)


def _stage_local_node(maa_src: Path, maa_dst: Path) -> None:
    """Opt-in local build. No package manager, credentials, recordings or unlisted tables."""
    src = (maa_src / "packet_sidecar").resolve()
    dst = maa_dst / "packet_sidecar"
    for rel in _LOCAL_NODE_FILES:
        path = (src / rel).resolve()
        if not path.is_relative_to(src) or not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Node.js 试用包缺少有效组件 {rel}")
    for rel in _LOCAL_NODE_FILES:
        _copy_file(src / rel, dst / rel)
    (dst / "README.md").write_text(
        "> 仅供本地验证，请勿直接公开分发此试用包。\n\n" + (dst / "README.md").read_text(encoding="utf-8"),
        encoding="utf-8", newline="\n",
    )


def _stage_project_files(
    repo_root: Path,
    stage_root: Path,
    *,
    alphaark: bool = False,
    complete: bool = False,
    full_experience: bool = False,
    local_node: bool = False,
    on_demand: bool = False,
) -> None:
    print("[1/5] 正在按白名单拷贝运行闭包...", flush=True)
    maa_src = repo_root / "stronghold_maa"
    maa_dst = stage_root / "stronghold_maa"

    for fname in MAA_ROOT_FILES:
        _copy_file(maa_src / fname, maa_dst / fname)
    if full_experience:
        _copy_file(maa_src / "desktop_app.py", maa_dst / "desktop_app.py")
        _copy_file(maa_src / "overlay_window.py", maa_dst / "overlay_window.py")
        _copy_file(maa_src / "bin" / "stronghold_cap.exe", maa_dst / "bin" / "stronghold_cap.exe")
        cap_c = maa_src / "native" / "stronghold_cap" / "ak-cap.c"
        _copy_file(cap_c, maa_dst / "native" / "stronghold_cap" / "ak-cap.c")
        proto_src_dir = maa_src / "data" / "stronghold_proto"
        proto_dst_dir = maa_dst / "data" / "stronghold_proto"
        for proto_name in STRONGHOLD_PROTO_RUNTIME_FILES:
            _copy_file(proto_src_dir / proto_name, proto_dst_dir / proto_name)

    _copy_tree_filtered(
        maa_src / "agent",
        maa_dst / "agent",
        skip_dir=lambda d: d.name == "__pycache__",
        skip_file=lambda f: f.suffix.lower() != ".py",
    )
    _copy_tree_filtered(
        maa_src / "ui",
        maa_dst / "ui",
        skip_dir=lambda d: d.name == "__pycache__",
        skip_file=lambda f: f.name.startswith(".") or _is_log_file(f),
    )
    # The console runs offline. A missing generated asset would leave the main view empty.
    ui_dir = maa_dst / "ui"
    index = (ui_dir / "index.html").read_text(encoding="utf-8")
    for name in re.findall(r'(?:src|href)="/ui/([A-Za-z0-9_-]+\.(?:js|css))"', index):
        asset = ui_dir / name
        if not asset.is_file() or not asset.stat().st_size:
            raise FileNotFoundError(f"作战台缺少静态资源 ui/{name}，请检查源码并在 frontend 目录运行 npm run build")
    _copy_file(maa_src / "config" / "maa_option.json", maa_dst / "config" / "maa_option.json")

    # Do not publish a partially built Node backend or copy a developer's reference data by default.
    if local_node:
        if not full_experience:
            raise ValueError("本地 Node 试用包需要 --full-experience")
        _stage_local_node(maa_src, maa_dst)

    # 流程模板、Pipeline、PP-OCRv4 与策略头像库
    _copy_tree_filtered(
        maa_src / "resource" / "base" / "image" / "stronghold_flow",
        maa_dst / "resource" / "base" / "image" / "stronghold_flow",
        skip_file=lambda f: f.suffix.lower() not in IMAGE_EXTS,
    )
    _copy_file(
        maa_src / "resource" / "base" / "pipeline" / "stronghold.json",
        maa_dst / "resource" / "base" / "pipeline" / "stronghold.json",
    )
    for ocr_name in ("det.onnx", "rec.onnx", "keys.txt"):
        _copy_file(
            maa_src / "resource" / "base" / "model" / "ocr" / ocr_name,
            maa_dst / "resource" / "base" / "model" / "ocr" / ocr_name,
        )
    _copy_file(
        maa_src / "resource" / "data" / "strategy_portraits_v2.npz",
        maa_dst / "resource" / "data" / "strategy_portraits_v2.npz",
    )

    # 干员头像（含普通与子目录精英/皮肤头像，控制台与日志可视化均使用）
    _copy_tree_filtered(
        maa_src / "data" / "operator_avatars",
        maa_dst / "data" / "operator_avatars",
        skip_file=lambda f: f.suffix.lower() not in IMAGE_EXTS,
    )

    # 按构建模式拷贝决策模型（不含旧 models/coop/ 与旧备份）
    if on_demand:
        # Do not inspect or copy the developer's models or local database.
        (maa_dst / "models.on-demand").write_text("1\n", encoding="ascii")
    elif complete or full_experience:
        _stage_alphaark(maa_src, maa_dst, exclusive=False)
        if full_experience and (maa_src / "models" / "alphaark_stable" / "manifest.json").is_file():
            _stage_alphaark_variant(
                maa_src,
                maa_dst,
                repo_root,
                model_dir="alphaark_stable",
                expected_variant="stable",
                title="AlphaArk 原版低换位",
                summary=(
                    "使用原版权重，保留当前棋盘参与评分，降低同名干员互换、整队移动和反复转向的频率。"
                    "此版本沿用低换位策略，不执行原版的额外战斗推演。"
                ),
                include_bloodwolf_scripts=False,
                patch_zip_name="stable-engine-patch-source.zip",
            )
        _stage_alphaark_variant(
            maa_src,
            maa_dst,
            repo_root,
            model_dir="alphaark_bloodwolf",
            expected_variant="bloodwolf",
            title="AlphaArk 血狼电表倒转超叠版（P2 速杀超叠 · 单人/联机全策略）",
            summary=(
                "基于 AlphaArk v0.3.0 经济网络扩展 13 列策略嵌入并升级为 P2 速杀超叠版"
                "（解除 300 层观测上限至 999 层、屏蔽无效连携枚举、已解除复奏锁定支持全策略直跑）。"
                "512 局配对盲测（真实摆位评分）：R14 通关率 92.2% / R15 隐藏首领通关率 85.4% / "
                "双电表均值 209.7 层（P90 333 层、最高 525 层）。"
            ),
        )
        _stage_unified_metav3(maa_src, maa_dst)
        _stage_extra_alphaark_models(maa_src, maa_dst)
    elif alphaark:
        _stage_alphaark(maa_src, maa_dst, exclusive=True)
    else:
        # The browser-only solo edition also starts without a bundled policy.
        (maa_dst / "models.on-demand").write_text("1\n", encoding="ascii")

    # 创建干净的运行时空目录（不包含任何个人截图、日志或本机校准配置）
    (maa_dst / "debug").mkdir(parents=True, exist_ok=True)
    (maa_dst / "presets").mkdir(parents=True, exist_ok=True)

    # stronghold_rl_ai 最小运行切片
    rl_src = repo_root / "stronghold_rl_ai"
    rl_dst = stage_root / "stronghold_rl_ai"
    for fname in RL_RUNTIME_FILES:
        _copy_file(rl_src / fname, rl_dst / fname)
    _copy_tree_filtered(
        rl_src / "data",
        rl_dst / "data",
        skip_dir=lambda d: d.name == "__pycache__",
        skip_file=lambda f: f.name.startswith(".") or _is_log_file(f),
    )

    # nana_placement 最小运行切片
    nana_src = repo_root / "nana_placement"
    nana_dst = stage_root / "nana_placement"
    for fname in NANA_RUNTIME_FILES:
        _copy_file(nana_src / fname, nana_dst / fname)

    # live_log_visualizer 完整运行代码与前端（不含 tests/README/__pycache__）
    viz_src = repo_root / "live_log_visualizer"
    viz_dst = stage_root / "live_log_visualizer"
    _copy_tree_filtered(
        viz_src,
        viz_dst,
        skip_dir=lambda d: d.name in ("__pycache__", "tests", ".pytest_cache"),
        skip_file=lambda f: f.name == "README.md" or f.suffix.lower() == ".pyc" or _is_log_file(f),
    )


# Only the released runner/weight combinations are eligible for redistribution.
# Pin the manifests (including file lists), then verify every file before staging.
_EXTRA_ALPHAARK_MODELS = {
    "alphaark_carry_v23": "7d31bc211b34e9027451de40b2641aa6f8bbb08ed154b199472d5eda5aad994b",
    "alphaark_carry_v2": "a990a938abd9f907175f0d15c843df2148587436a37813201f546c2e2838e8ed",
    "alphaark_rain_hs5": "5dd641cd083a725482cc3aa704f612308ab511a0f9218f446bdf497ddde2e592",
}


def _stage_extra_alphaark_models(maa_src: Path, maa_dst: Path) -> None:
    """Source-only checkouts can omit a model. A partial installation must fail the build."""
    import json

    for variant, expected in _EXTRA_ALPHAARK_MODELS.items():
        src = maa_src / "models" / variant
        if not src.exists():
            continue
        manifest = src / "manifest.json"
        if (not manifest.is_file() or not manifest.resolve().is_relative_to(src.resolve())
                or src.resolve().parent != (maa_src / "models").resolve()):
            raise RuntimeError(f"{variant} 安装不完整或目录无效")
        data = manifest.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"{variant} 组件清单与发布版本不符")
        info = json.loads(data)
        if info["variant"] != variant or info["api"] != 1:
            raise RuntimeError(f"{variant} 清单与目标不符")
        dst = maa_dst / "models" / variant
        for filename, digest in info["sha256"].items():
            component = (src / filename).resolve()
            if (not component.is_relative_to(src.resolve()) or not component.is_file()
                    or hashlib.sha256(component.read_bytes()).hexdigest() != digest):
                raise RuntimeError(f"{variant} 组件校验失败 {filename}")
            _copy_file(component, dst / filename)
        (dst / "manifest.json").write_bytes(data)


def _stage_unified_metav3(maa_src: Path, maa_dst: Path) -> None:
    """Stage only declared MetaV3 components, including the separate V6.1 profile."""
    import json

    src = maa_src / "models" / "unified_metav3"
    manifest = src / "manifest.json"
    if not manifest.is_file():
        if (src / "alphaark_cpu.exe").exists() or (src / "carry_v61").exists():
            raise RuntimeError("MetaV3 安装不完整，未找到 manifest.json")
        return  # Source-only checkouts do not include the optional model.
    raw = manifest.read_bytes()
    meta = json.loads(raw)
    hashes = meta.get("sha256")
    if (meta.get("variant") != "unified_metav3" or meta.get("api") != 1
            or not isinstance(hashes, dict)):
        raise RuntimeError("MetaV3 组件清单无效")
    required = {
        "alphaark_cpu.exe", "econ-v0.3.2", "econ-v0.3.2.json",
        "placement-v0.2.0.genrs", "placement-scorer-v0.1.0.bin",
    }
    if not (required | {"UnifiedBrain-MetaV3-source.zip", "LICENSE", "NOTICE.md"}) <= hashes.keys():
        raise RuntimeError("MetaV3 缺少推理器、权重、源码或许可文件")
    if "profiles" in meta or (src / "carry_v61").exists() or any(n.startswith("carry_v61/") for n in hashes):
        expected = {"band_bonus": "carry_v61", "band_amiya": "carry_v61"}
        shared = {n for n in hashes if n.startswith(("data/", "training/"))}
        shared.update(("alphaark_cpu.exe", "placement-scorer-v0.1.0.bin"))
        if (meta.get("profiles") != expected
                or any("carry_v61/" + n not in hashes for n in required)
                or any(hashes.get("carry_v61/" + n) != hashes[n] for n in shared)):
            raise RuntimeError("MetaV3 兜底版组件不完整或与上限版引擎不一致")

    dst = maa_dst / "models" / "unified_metav3"
    for name, digest in hashes.items():
        if (any(x in name for x in ("..", "\\", ":")) or name.startswith("/")
                or Path(name).as_posix() != name or name.lower() == "manifest.json"):
            raise RuntimeError(f"MetaV3 组件路径无效 {name}")
        path = (src / name).resolve()
        if (not path.is_relative_to(src.resolve()) or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise RuntimeError(f"MetaV3 组件校验失败 {name}")
        _copy_file(path, dst / name)
    (dst / "manifest.json").write_bytes(raw)


def _alphaark_release(maa_root: Path, *, stable: bool = False) -> dict[str, str]:
    """Identify the installed weight set, keeping original and stable directories separate."""
    import json

    directory = "alphaark_stable" if stable else "alphaark"
    manifest = json.loads((maa_root / "models" / directory / "manifest.json").read_bytes())
    commit = manifest.get("commit", "")
    files = manifest.get("sha256")
    if (manifest.get("variant") != ("stable" if stable else None) or not isinstance(files, dict)
            or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise RuntimeError("AlphaArk 原版清单缺少有效提交号或文件清单")

    def version(pattern: str) -> str:
        matches = [m[1] for name in files if (m := re.fullmatch(pattern, name))]
        if len(matches) != 1:
            raise RuntimeError("无法确定 AlphaArk 原版组件版本，请检查文件是否缺失或混用")
        return matches[0]

    return {
        "aa_commit": commit,
        "aa_econ": version(r"econ-(v[0-9]+\.[0-9]+\.[0-9]+)"),
        "aa_placement": version(r"placement-(v[0-9]+\.[0-9]+\.[0-9]+)\.genrs"),
        "aa_scorer": version(r"placement-scorer-(v[0-9]+\.[0-9]+\.[0-9]+)\.bin"),
    }


def _stage_alphaark(maa_src: Path, maa_dst: Path, *, exclusive: bool = True) -> None:
    """No training artifacts, user configuration, or extra files beside the runner."""
    import json
    src = maa_src / "models" / "alphaark"
    dst = maa_dst / "models" / "alphaark"
    manifest = json.loads((src / "manifest.json").read_bytes())
    for name, expected in manifest["sha256"].items():
        path = (src / name).resolve()
        if not path.is_relative_to(src.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"AlphaArk 组件校验失败 {name}")
        _copy_file(path, dst / name)
    for name in ("manifest.json", "AlphaArk-source.zip"):
        _copy_file(src / name, dst / name)
    # Match the versions of the bundled input backend. The archives are the
    # unmodified GitHub codeload ZIPs for the revisions in alphaark/README.md.
    for file, digest in {
        "MaaFramework-5.16.1-source.zip": "40a94b103f5874b4b03b5de941cba6f503318c88a55f6aac6960bdca2f5f25c1",
        "MaaTouch-1.1.0-source.zip": "0a2669e0dc31423bf2c821aa937d3c32d48c6aa457dc15c106e1011199fa754e",
        "StrongholdAssistant/NOTICE": "63a12f05556f089bfbf6e680480d8df8c6003e8bb202f036f19de2479a2d6709",
        "StrongholdAssistant/LICENSE": "3ddf9be5c28fe27dad143a5dc76eea25222ad1dd68934a047064e56ed2fa40c5",
        "StrongholdAssistant/LICENSE.upstream": "1c6e9e030528f12221da1095d0ce87886ac4c48f8a553c4ab978cf37178e9b18",
    }.items():
        original = src / "licenses" / file
        if hashlib.sha256(original.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"分发声明或依赖源码校验失败 {file}")
        _copy_file(original, dst / "licenses" / file)
    _copy_file(maa_src / "alphaark/README.md", dst / "README.md")
    _copy_file(maa_src / "alphaark/selfcheck.py", maa_dst / "alphaark_selfcheck.py")
    (dst / "portable.default").write_bytes(b"default=alphaark\n")
    if exclusive:
        (maa_dst / "alphaark.only").write_bytes(b"alphaark\n")


def _stage_alphaark_variant(
    maa_src: Path,
    maa_dst: Path,
    repo_root: Path,
    *,
    model_dir: str,
    expected_variant: str,
    title: str,
    summary: str,
    include_bloodwolf_scripts: bool = True,
    patch_zip_name: str = "multiband-engine-patch-source.zip",
) -> None:
    """按 manifest.json 严格校验并打包 AlphaArk 衍生高胜率系列模型，附带脱敏补丁源码与许可声明。"""
    import json

    src = maa_src / "models" / model_dir
    dst = maa_dst / "models" / model_dir
    manifest_path = src / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 AlphaArk 变体清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("variant") != expected_variant:
        raise RuntimeError(f"AlphaArk 变体标识不匹配：{model_dir} -> {manifest.get('variant')!r}")
    for name, expected in manifest["sha256"].items():
        path = (src / name).resolve()
        if not path.is_relative_to(src.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"AlphaArk 变体组件校验失败 {model_dir}/{name}")
        _copy_file(path, dst / name)
    _copy_file(manifest_path, dst / "manifest.json")

    # 随附脱敏后的引擎补丁源码包，确保 GPL-3.0 源码交付完整闭环
    patch_zip = dst / patch_zip_name
    build_script = repo_root / "nana_placement" / "alphaark_bloodwolf" / "build_relocatable_sh_env.py"
    p2_build_script = repo_root / "nana_placement" / "alphaark_bloodwolf" / "build_p2_sh_env.py"
    cpu_rs = maa_src / "alphaark" / "alphaark_cpu.rs"
    with zipfile.ZipFile(patch_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.comment = b""
        if include_bloodwolf_scripts and build_script.is_file():
            txt = build_script.read_text(encoding="utf-8")
            txt = txt.replace(r'Path(r"E:\aa_bw_build")', 'Path(tempfile.mkdtemp(prefix="aa_bw_build_"))')
            zi = zipfile.ZipInfo("build_relocatable_sh_env.py", date_time=NEUTRAL_ZIP_TIME)
            zf.writestr(zi, txt.encode("utf-8"))
        if include_bloodwolf_scripts and p2_build_script.is_file():
            txt_p2 = p2_build_script.read_text(encoding="utf-8")
            zi = zipfile.ZipInfo("build_p2_sh_env.py", date_time=NEUTRAL_ZIP_TIME)
            zf.writestr(zi, txt_p2.encode("utf-8"))
        if cpu_rs.is_file():
            zi = zipfile.ZipInfo("alphaark_cpu.rs", date_time=NEUTRAL_ZIP_TIME)
            zf.writestr(zi, cpu_rs.read_bytes())

    upstream_pin = "393a6cae23bc9e83455260c50568ac8325348459"
    upstream_tag = "v0.3.0"
    if expected_variant == "stable":
        versions = _alphaark_release(maa_src, stable=True)
        upstream_pin, upstream_tag = versions["aa_commit"], versions["aa_econ"]
        summary += (
            f" 经济网络 {versions['aa_econ']}，摆位生成器 {versions['aa_placement']}，"
            f"评分器 {versions['aa_scorer']}。"
        )
    variant_readme = (
        f"# {title}\n\n"
        f"{summary}\n\n"
        "## 上游出处与许可说明\n\n"
        f"- 上游引擎与基础架构来自 [Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/tree/{upstream_pin})（[{upstream_tag} Release](https://github.com/Archettto/alpha-ark/releases/tag/{upstream_tag})）与 [sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)。\n"
        f"- 引擎代码按 GPL-3.0-or-later 提供：上游基线源码见 `../alphaark/AlphaArk-source.zip`，衍生引擎与本地 CPU 适配补丁源码见同目录 `{patch_zip_name}`。\n"
        "- 摆位生成器与评分器保留 AlphaArk 原版权重（CC BY-NC 4.0），这些权重未经另行授权不得商用，请保留同目录 `LICENSE`、`NOTICE.md`、`upstream-LICENSE`、`upstream-NOTICE.md`。\n"
    )
    (dst / "README.md").write_text(variant_readme, encoding="utf-8", newline="\n")


def _enable_portable_high_risk_verification(stage_root: Path) -> None:
    """便携版只调整棋盘回核范围。遇障强制继续沿用控制台与执行器的共同默认值。"""
    p_web = stage_root / "stronghold_maa" / "web_ui.py"
    txt_web = p_web.read_text(encoding="utf-8")
    txt_web = _replace_once(
        txt_web,
        '"board_verify_mode": "full",',
        '"board_verify_mode": "high_risk",',
        "便携版 web_ui 默认开启仅高危格回核(默认值)",
    )
    txt_web = _replace_once(
        txt_web,
        'bv_mode = str(raw.get("board_verify_mode") or "").strip().lower()\n                    state["board_verify_mode"] = "high_risk" if bv_mode == "high_risk" else "full"',
        'bv_mode = str(raw.get("board_verify_mode") or "high_risk").strip().lower()\n                    state["board_verify_mode"] = "full" if bv_mode == "full" else "high_risk"',
        "便携版 web_ui 默认开启仅高危格回核(缺省读值)",
    )
    p_web.write_text(txt_web, encoding="utf-8", newline="\n")

    p_main = stage_root / "stronghold_maa" / "agent" / "main.py"
    txt_main = p_main.read_text(encoding="utf-8")
    txt_main = _replace_once(
        txt_main,
        '"board_verify_mode": BOARD_VERIFY_MODE_FULL,',
        '"board_verify_mode": BOARD_VERIFY_MODE_HIGH_RISK,',
        "便携版 main 默认开启仅高危格回核(默认值)",
    )
    txt_main = _replace_once(
        txt_main,
        'state["board_verify_mode"] = normalize_board_verify_mode(raw.get("board_verify_mode"))',
        'state["board_verify_mode"] = normalize_board_verify_mode(raw.get("board_verify_mode", BOARD_VERIFY_MODE_HIGH_RISK))',
        "便携版 main 默认开启仅高危格回核(缺省读值)",
    )
    p_main.write_text(txt_main, encoding="utf-8", newline="\n")


def _customize_complete(stage_root: Path) -> None:
    """完整便携版：默认选中 AlphaArk、默认关闭安全暂停遮罩（开启遇障强制继续）并默认开启仅高危格回核提速，保留全部单人/联机通用引擎。"""
    _enable_portable_high_risk_verification(stage_root)

    bat = (
        '@echo off\r\ncd /d "%~dp0"\r\nchcp 65001 >nul\r\n'
        '"%~dp0runtime\\python\\python.exe" -B -X utf8 -s -E "%~dp0stronghold_maa\\alphaark_selfcheck.py"\r\n'
        'set "AA_RESULT=%ERRORLEVEL%"\r\nif /I not "%~1"=="--no-pause" pause\r\nexit /b %AA_RESULT%\r\n'
    )
    (stage_root / "离线自检.bat").write_bytes(bat.encode("utf-8"))

    guide = """# 卫戍协议实机助手 V8.2 · AlphaArk 高胜率全系列绿色便携版（Windows x64）

本压缩包为**完整开箱即用绿色便携版（单人 20 难 / 联机通用模型版）**，已内置隔离便携 Python 运行环境、MaaFramework、ONNX Runtime、PP-OCRv4 识别模型、干员彩色头像库、日志可视化回放台，以及**AlphaArk 系列、MetaV3 和两套纯规则脚本**。无需安装 Python、Rust 或 CUDA，解压即可直接运行。

## 一、快速上手步骤

1. **完整解压压缩包**：请先解压到本地可写短路径（例如 `D:\\Games\\StrongholdAI`），**切勿**在压缩软件预览窗口中直接双击 `.bat`。
2. **可选离线自检**：双击 **`离线自检.bat`**，快速校验 AlphaArk 引擎、权重哈希、OCR 与地图数据（纯离线，不连模拟器、不发触控）。
3. **启动游戏或模拟器**：支持 MuMu 12、雷电 9（需开启本地 ADB 调试）、通用 ADB 模拟器或 PC 官服窗口。
4. **双击 `启动实机控制台.bat`**：自动启动本地控制服务并打开浏览器控制台（默认 `http://127.0.0.1:8765/`，端口冲突时自动换口）。
   - 控制台首次打开会**默认选中推荐的原版 AlphaArk 模型**；
   - 本便携版已**默认开启「仅高危格回核·提速」**（位于「启动前重置记忆」旁边）：正常两帧确认或已详情核验的格子跳过回合初重复点查，大幅缩短准备耗时；若 HUD 人口与记录不符会自动升级全量回核，随时可取消勾选切回全量回核；
   - 本便携版默认启用「遇障强制继续」和「识别不清时点详情栏查名」。原生抓包回执超时后会核对画面和资金，有明确干员时点开详情查名。证据不足时跳过争议动作，等待画面恢复，不自动暂停。需要严格复核时可在「人工接管」中关闭强制继续。手动暂停、停止和就绪前暂停始终有效。
   - 在右上角「设备与偏好 → 设备连接」选择对应模拟器并执行一次「画面自检」确认识别无误，即可开始全自动单人托管。
5. **日志回放台**：双击 **`启动日志可视化演示.bat`** 可在本地复盘对局日志（默认 `http://127.0.0.1:8785/`）。

## 二、单人和联机可选的策略

在控制台左侧「推理引擎」选择 **通用 AI 模型（AlphaArk / ONNX）** 后，可在模型列表中一键切换全部内置通用模型：

1. **`AlphaArk · 原版（单人/联机通用）`（`alphaark`，推荐首选）**
   - 原版经济 `{aa_econ}`、摆位生成 `{aa_placement}`、评分 `{aa_scorer}`，**已解除复奏锁定**（默认优先复奏 `band_bonus`，也支持自由指定或锁定任意策略）。
   - 已通过规程 20 难从自动开局到 R15 隐藏首领完胜结算全程零人工干预实机验证。
2. **`AlphaArk · 血狼电表倒转超叠版（P2 速杀超叠 · 全策略）`（`alphaark_bloodwolf`，强力推荐）**
   - 升级为 **P2 速杀超叠引擎**（解除 300 层观测上限至 999 层、屏蔽无效连携枚举），同样**已解除复奏锁定**，原生直跑全策略且擅长拉高远见/奇迹双电表与速杀首领。
   - 512 局配对盲测（真实摆位评分）：**R14 通关率 92.2% / R15 隐藏首领通关率 85.4% / 双电表均值 209.7 层（P90 333 层、最高 525 层）**。
3. **MetaV3 和 AlphaArk 衍生版**
   - MetaV3 提供上限与兜底两个配置。已安装的变体可从模型选择框独立选用。
4. **纯规则零权重引擎**
   - 同时内置 **奈奈纯规则脚本** 与 **gpt6.3Astra规则脚本**（规则与通用 ONNX 引擎支持自定义预设阵容锁位）。

## 三、新版亮点与联机试跑提示

- **锁定手选策略**。选择具体开局策略后可勾选「锁定手选策略」。策略不可用时任务暂停，等待手动处理。
- **单人 / 联机模式切换**：通用模型均支持切换到「联机模式」（内置联机低延时参数、防误进单人护栏、4 人轮选策略备选顺位、6 选项动态悬赏/奖励识别与官方倒计时预算收口）。
  - 联机开启「自动连打」后，会从「联合模拟」大厅自动搜寻队友，沿用当前难度和搜寻方式。只打一局时请关闭连打，手动匹配后启动托管。

> 使用 AlphaArk 系列时请保持自定义预设阵容关闭、保持详情查名与自动穿装开启、窗口无遮挡；需要人工接手时随时点击暂停。

## 四、AlphaArk 上游出处与开源许可声明

- **上游 AI 引擎与原模型权重出处**：[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/tree/{aa_commit})（原始推理权重来自 [AlphaArk {aa_econ} Release](https://github.com/Archettto/alpha-ark/releases/tag/{aa_econ})）。
- **上游仿真规则与 V3_1_1 数据出处**：[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)。
- **协议与非商业声明**：
  - AlphaArk 原模型权重与评测报告采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可，**未经另行授权不得商用这些权重或以收费方式分发**。
  - 修改后的推理引擎代码按 GPL-3.0-or-later 提供，对应源码包已随包附于 `stronghold_maa/models/alphaark/AlphaArk-source.zip` 及变体目录 `stronghold_maa/models/alphaark_bloodwolf/multiband-engine-patch-source.zip`，同时保留 `MaaFramework`、`MaaTouch`、`StrongholdAssistant` 等上游源码与声明文件（见 `stronghold_maa/models/alphaark/licenses/` 与 `README.md`）。
  - 本版本未经原作者或游戏官方背书，所有 Web 服务仅监听本机回环 `127.0.0.1`，绝不上传截图、日志或账号信息。游戏相关素材与数据归原权利人所有。
"""
    guide = guide.format(**_alphaark_release(stage_root / "stronghold_maa"))
    (stage_root / "使用说明.md").write_text(guide, encoding="utf-8", newline="\n")


def _customize_alphaark(stage_root: Path) -> None:
    maa = stage_root / "stronghold_maa"
    index = maa / "ui/index.html"
    html = index.read_text(encoding="utf-8")
    html, count = re.subn(r'(<select id="selBrain"[^>]*>).*?(</select>)',
                          r'\1<option value="onnx">AlphaArk · 原版 CPU 引擎</option>\2', html, flags=re.S)
    if count != 1:
        raise RuntimeError("AlphaArk 引擎入口未匹配")
    html = html.replace("单人兜底模型", "单人决策模型")
    index.write_text(html, encoding="utf-8", newline="\n")
    bat = (
        '@echo off\r\ncd /d "%~dp0"\r\nchcp 65001 >nul\r\n'
        '"%~dp0runtime\\python\\python.exe" -B -X utf8 -s -E "%~dp0stronghold_maa\\alphaark_selfcheck.py"\r\n'
        'set "AA_RESULT=%ERRORLEVEL%"\r\nif /I not "%~1"=="--no-pause" pause\r\nexit /b %AA_RESULT%\r\n'
    )
    (stage_root / "离线自检.bat").write_bytes(bat.encode())
    guide = """# AlphaArk 单人 20 难 · Windows x64 实机适配体验版

1. 解压整个文件夹，建议使用可写的短路径。先双击「离线自检.bat」，检查引擎、权重、工作台和地图。无需另装 Python、Rust、CUDA 或训练环境。离线自检不会连接游戏或发送操作。
2. 双击「启动实机控制台.bat」，保留命令窗口。在浏览器里选择实际设备。若已有其他版本运行，请核对页面所选引擎为 AlphaArk。
3. 游戏选择单人 20 难和二重奏（复奏），手动确认禁用组和自编。作者训练时的五阶自选池仅包含莫菲丝与赤刃明霄陈。进入休整期，展开商店并关闭弹窗。先用「画面自检」和「演练预览」核对回合、地图、余额与卡位。首次测试建议只跑单回合，并开启摆完暂停。
4. 自动执行会实际点击、买卖和移动干员。请保持窗口无遮挡，保留详情查名与自动穿装开关，关闭自定义阵容预设。需要接手时点暂停，核对后再继续。不要同时运行其他控制端。

实际识别与触控可能失败，不能保证胜率。使用前请确认游戏及所在平台的规则，自行决定是否运行。引擎不会自动切换到其他策略。模型不可用时请完整重新解压，识别不到地图时可手工指定。请勿公开含账号信息的截图或日志。

[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/releases/tag/{aa_econ}) 的原模型权重未经修改，按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 提供，禁止售卖、付费分发及商业使用。修改过的推理引擎使用 GPL-3.0-or-later，附有对应源码。请保留全部原作者声明、许可和源码。本项目未经原作者或游戏官方背书。游戏相关素材与数据不在上述授权范围内，转发前请另行确认使用权。

详细适配说明、来源链接、声明和对应源码包见 stronghold_maa/models/alphaark/README.md 及其同目录文件。
"""
    guide = guide.format(**_alphaark_release(stage_root / "stronghold_maa"))
    (stage_root / "使用说明.md").write_text(guide, encoding="utf-8", newline="\n")


def _customize_full_experience(stage_root: Path, *, on_demand: bool = False) -> None:
    """
    全内容桌面体验版：
      - 默认开启「遇障强制继续」，可在「人工接管」中关闭；
      - 默认开启「仅高危格回核·提速」（board_verify_mode=high_risk，用于 OCR 模式提速）；
      - 内置独立桌面端窗口（PySide6 + WebEngine）、棋盘透明悬浮窗（出怪路线 + 建议箭头 + 能天使 HUD）、
        纯被动本地旁路抓包快速模式（stronghold_cap.exe）、AI 战斗预测与手操辅助建议、能天使主题、
        全 61 策略自动选策，以及 AlphaArk 原版 / 稳态低换位版 / 血狼 P2 超叠版、MetaV3 与两套纯规则脚本。
    """
    _enable_portable_high_risk_verification(stage_root)

    # 便携版专用管理员自提权脚本（仅调用包内便携 Python，彻底消除启动 ETW 抓包时的重复 UAC 弹窗）
    ps1_admin = (
        "param(\r\n"
        "    [switch]$WebOnly,\r\n"
        "    [switch]$Overlay,\r\n"
        "    [int]$Port = 0\r\n"
        ")\r\n"
        "$ErrorActionPreference = 'Stop'\r\n"
        "$pkgRoot = Split-Path -Parent $PSScriptRoot\r\n"
        "$pyExe = Join-Path $pkgRoot 'runtime\\python\\python.exe'\r\n"
        "if (-not (Test-Path -LiteralPath $pyExe)) {\r\n"
        "    throw '未找到内置便携 Python，请先完整解压压缩包后再运行。'\r\n"
        "}\r\n"
        "$entryName = if ($WebOnly) { 'web_ui.py' } else { 'desktop_app.py' }\r\n"
        "$entryPath = Join-Path $pkgRoot (Join-Path 'stronghold_maa' $entryName)\r\n"
        "$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())\r\n"
        "$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\r\n"
        "$pyArgs = @('-B', '-X', 'utf8', '-s', '-E', $entryPath)\r\n"
        "if ($WebOnly) {\r\n"
        "    $wp = if ($Port -gt 0) { $Port } else { 8765 }\r\n"
        "    $pyArgs += @('--host', '127.0.0.1', '--port', [string]$wp)\r\n"
        "} else {\r\n"
        "    if ($Port -gt 0) { $pyArgs += @('--port', [string]$Port) }\r\n"
        "    if ($Overlay) { $pyArgs += '--overlay' }\r\n"
        "}\r\n"
        "if (-not $isAdmin) {\r\n"
        "    $elevatedArgs = foreach ($item in $pyArgs) { '\"' + $item + '\"' }\r\n"
        "    Start-Process -FilePath $pyExe -ArgumentList $elevatedArgs -WorkingDirectory $pkgRoot -Verb RunAs\r\n"
        "    exit 0\r\n"
        "}\r\n"
        "$env:PYTHONUTF8 = '1'\r\n"
        "$env:PYTHONIOENCODING = 'utf-8'\r\n"
        "$env:PYTHONNOUSERSITE = '1'\r\n"
        "$env:PYTHONDONTWRITEBYTECODE = '1'\r\n"
        "Set-Location -LiteralPath $pkgRoot\r\n"
        "& $pyExe @pyArgs\r\n"
        "exit $LASTEXITCODE\r\n"
    )
    (stage_root / "runtime" / "launch_portable_admin.ps1").write_bytes(ps1_admin.encode("utf-8-sig"))

    bat_desktop_admin = (
        '@echo off\r\n'
        'setlocal\r\n'
        'cd /d "%~dp0"\r\n'
        'chcp 65001 >nul\r\n'
        'title 卫戍协议独立桌面端（管理员·抓包快速推荐）\r\n'
        'if not exist "%~dp0runtime\\python\\python.exe" (\r\n'
        '  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n'
        '  pause\r\n'
        '  exit /b 1\r\n'
        ')\r\n'
        'echo [卫戍协议] 正在以管理员权限启动独立桌面端（后续开启 ETW 抓包快速模式免重复 UAC 弹窗）...\r\n'
        'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime\\launch_portable_admin.ps1" %*\r\n'
        'if errorlevel 1 pause\r\n'
    )
    (stage_root / "启动桌面端控制台(管理员·抓包推荐).bat").write_bytes(bat_desktop_admin.encode("utf-8"))

    bat_desktop = (
        '@echo off\r\n'
        'cd /d "%~dp0"\r\n'
        'chcp 65001 >nul\r\n'
        'set PYTHONUTF8=1\r\n'
        'set PYTHONIOENCODING=utf-8\r\n'
        'set PYTHONNOUSERSITE=1\r\n'
        'set PYTHONDONTWRITEBYTECODE=1\r\n'
        'title 卫戍协议独立桌面端控制台\r\n'
        'set "PY_EXE=%~dp0runtime\\python\\python.exe"\r\n'
        'if not exist "%PY_EXE%" (\r\n'
        '  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n'
        '  pause\r\n'
        '  exit /b 1\r\n'
        ')\r\n'
        'echo [卫戍协议] 正在启动独立桌面端控制台（内嵌窗口，无需外部浏览器）...\r\n'
        '"%PY_EXE%" -X utf8 -s -E "%~dp0stronghold_maa\\desktop_app.py" %*\r\n'
        'if errorlevel 1 pause\r\n'
    )
    (stage_root / "启动桌面端控制台.bat").write_bytes(bat_desktop.encode("utf-8"))
    for label, flag in (("花屏兼容", "--software-gpu"), ("硬件加速", "--hardware-gpu")):
        launch = bat_desktop.replace('desktop_app.py" %*', f'desktop_app.py" {flag} %*')
        (stage_root / f"启动桌面端控制台({label}).bat").write_bytes(launch.encode("utf-8"))

    bat_overlay = (
        '@echo off\r\n'
        'cd /d "%~dp0"\r\n'
        'chcp 65001 >nul\r\n'
        'set PYTHONUTF8=1\r\n'
        'set PYTHONIOENCODING=utf-8\r\n'
        'set PYTHONNOUSERSITE=1\r\n'
        'set PYTHONDONTWRITEBYTECODE=1\r\n'
        'title 卫戍协议棋盘透明悬浮窗\r\n'
        'set "PY_EXE=%~dp0runtime\\python\\python.exe"\r\n'
        'if not exist "%PY_EXE%" (\r\n'
        '  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n'
        '  pause\r\n'
        '  exit /b 1\r\n'
        ')\r\n'
        'echo [透明悬浮窗] 正在连接本机控制台（http://127.0.0.1:8765）并贴合游戏棋盘...\r\n'
        'echo 快捷键：Ctrl+Shift+O 显示/隐藏  ^|  Ctrl+Shift+L 锁定穿透/解锁微调\r\n'
        '"%PY_EXE%" -X utf8 -s -E "%~dp0stronghold_maa\\overlay_window.py" --api http://127.0.0.1:8765 %*\r\n'
        'if errorlevel 1 pause\r\n'
    )
    (stage_root / "启动棋盘透明悬浮窗.bat").write_bytes(bat_overlay.encode("utf-8"))

    bundled_node = (stage_root / "runtime/node/node.exe").is_file()
    bat_selfcheck = (
        '@echo off\r\n'
        'cd /d "%~dp0"\r\n'
        'chcp 65001 >nul\r\n'
        'set PYTHONUTF8=1\r\n'
        'set PYTHONIOENCODING=utf-8\r\n'
        'set PYTHONNOUSERSITE=1\r\n'
        'set PYTHONDONTWRITEBYTECODE=1\r\n'
        'set "PY_EXE=%~dp0runtime\\python\\python.exe"\r\n'
        'echo === [1/3] AlphaArk 引擎与权重哈希离线自检 ===\r\n'
        '"%PY_EXE%" -B -X utf8 -s -E "%~dp0stronghold_maa\\alphaark_selfcheck.py"\r\n'
        'set "AA_RESULT=%ERRORLEVEL%"\r\n'
        'if not "%AA_RESULT%"=="0" goto :done\r\n'
        'echo.\r\n'
        'echo === [2/3] 独立桌面端、透明悬浮窗与被动抓包安全审计 ===\r\n'
        '"%PY_EXE%" -B -X utf8 -s -E -c "import PySide6, overlay_window, desktop_app; from agent.packet_capture import audit_passive_capture_safety; a = audit_passive_capture_safety(); assert overlay_window.overlay_available() and a[\'safe\'] and not a[\'violations\']; print(\'[OK] PySide6=\'+PySide6.__version__+\' | 悬浮窗=就绪 | 纯被动抓包审计=通过\')"\r\n'
        'set "AA_RESULT=%ERRORLEVEL%"\r\n'
        'if not "%AA_RESULT%"=="0" goto :done\r\n'
        'echo.\r\n'
        'echo === [3/3] 原生被动抓包器探测（只读网卡信息） ===\r\n'
        '"%~dp0stronghold_maa\\bin\\stronghold_cap.exe" --net-info\r\n'
        'set "AA_RESULT=%ERRORLEVEL%"\r\n'
        ':done\r\n'
        'if /I not "%~1"=="--no-pause" pause\r\n'
        'exit /b %AA_RESULT%\r\n'
    )
    if bundled_node:
        node_check = (
            'if not "%AA_RESULT%"=="0" goto :done\r\n'
            'echo === [4/4] 内置 Node.js、辅助程序和协议表（不启动抓包） ===\r\n'
            'setlocal\r\n'
            'set "NODE_OPTIONS="\r\n'
            'set "NODE_PATH="\r\n'
            '"%~dp0runtime\\node\\node.exe" "%~dp0stronghold_maa\\packet_sidecar\\dist\\sidecar.cjs" --self-check\r\n'
            'set "AA_RESULT=%ERRORLEVEL%"\r\n'
            'if not "%AA_RESULT%"=="0" goto :done\r\n'
            '"%~dp0stronghold_maa\\packet_sidecar\\bin\\ak-cap.exe" --version\r\n'
            'set "AA_RESULT=%ERRORLEVEL%"\r\n'
        )
        bat_selfcheck = bat_selfcheck.replace("/3]", "/4]").replace("\r\n:done", "\r\n" + node_check + ":done")
    if on_demand:
        bat_selfcheck = _replace_once(
            bat_selfcheck, "AlphaArk 引擎与权重哈希离线自检", "工作台与已登记模型离线自检", "按需版自检标题")
        bat_selfcheck = _replace_once(
            bat_selfcheck, r'stronghold_maa\alphaark_selfcheck.py"',
            r'stronghold_maa\model_library.py" selfcheck', "按需版模型自检")
    (stage_root / "离线自检.bat").write_bytes(bat_selfcheck.encode("utf-8"))

    if on_demand:
        guide = f"""# 卫戍协议助手 V{FULL_EXPERIENCE_VERSION} · 桌面按需版

本包自带 Python、桌面控制台、OCR 识别资源和单人规则脚本。作战台启动时检查 GitHub 模型清单，权重由你选择并手动安装。「模型库 → 可更新」查看正式包升级，「社区」查看收录动态。

1. 请使用新的可写目录，保留原版本和已有预设。可以先双击「离线自检.bat」，没有安装模型也能完成。
2. 双击「启动桌面端控制台.bat」。默认采用兼容渲染。如果窗口有黑块或残影，可退出后运行「启动桌面端控制台(花屏兼容).bat」。需要硬件加速时，改用「启动桌面端控制台(硬件加速).bat」。如果只用单人规则脚本，可直接选择 Astra 或奈奈。
3. 使用 AI 时，打开「模型库 → 检查更新」，安装一款模型并点「选用」。本地 ONNX 或可信 .shmodel 文件可通过「本地导入」添加。安装后可离线使用。
4. 断网安装时，请将 R3 目录 catalog.json 和所有组件 ZIP 放在同一个文件夹。从程序根目录运行下方命令，将路径和模型 ID 换成自己的选择。阿米娅 S62 IT64 用 alphaark_carry_v4_amiya，复奏 S54 IT24 用 alphaark_carry_v4_bonus。两套可以分别安装和选用，切换策略不会替换已选模型。

```powershell
.\\runtime\\python\\python.exe -X utf8 stronghold_maa/model_library.py install alphaark_carry_v23 --from-dir D:\\StrongholdModels
```

5. 更新程序时，点作战台右上角「程序更新 → 检查更新」，选择 GitHub 上的版本和文件，下载后确认校验结果。安装包需要再次确认启动，便携 ZIP 只解压到新目录。旧版本可能没有模型库和更新入口。

6. 联机请先选好联合模拟、难度和搜寻方式。自动托管开启「自动连打」后会自动搜寻队友，关闭后请手动匹配。已发起的搜寻需在游戏内取消。出现联机重连或限制提示时，工作台会等待，限制提示请自行查看。

离线组件可从项目主页链接的独立模型库 Releases 获取。不同版本在「模型库」内切换。请先停止实机任务。备份时同时保留 stronghold_maa/models 和 stronghold_maa/model_library。

抓包驱动不随包安装。只使用 OCR 时可普通启动。首次操作请核对设备和画面自检结果，检查「人工接管」里的「遇障强制继续」等设置。
"""
        (stage_root / "使用说明.md").write_text(guide, encoding="utf-8", newline="\n")
        return

    guide = """# 卫戍协议实机助手 V{app_version} · Windows x64 桌面体验版

**本工具免费提供。** 无需购买激活码或加入付费群。核对压缩包时请使用同一版本的 SHA-256。

## 开始使用

1. 完整解压到新的可写目录。请保留旧目录里的预设，不要叠加 旧版的补丁、增量包或模型文件。
2. 先双击 `离线自检.bat`。自检只检查本地组件和模型，不会连接游戏。
3. 抓包推荐双击 `启动桌面端控制台(管理员·抓包推荐).bat`。纯 OCR 可以使用 `启动桌面端控制台.bat`。打开游戏，在作战台选择设备，先做画面自检。
4. 停止托管后，在单人或联机的「通用 AI 模型」里选权重。单人和联机分别记忆选项。切换策略和自动连打不会替换权重。
5. 联机开启「自动连打」后从「联合模拟」大厅自动搜寻队友，沿用当前难度和搜寻方式。只测一局请关闭连打并手动匹配。锁定复奏前先关闭自动刷角标。彩色角标才表示已满，金标仍可继续刷。

## 这版改了什么

- 在「通用 AI 模型」选择「AlphaArk · 四策略兜底 V2.3 IT64（999 层）」。复奏、阿米娅、私募基金和重点监护排在联机默认备选前四位。原有 V2 IT20 独立保留。
- 可露希尔主题下，选卡和确认购买共用当前画面的主题坐标。单人空场遇到识别中断时，允许在同回合恢复部署。
- 移动回执超时时，每席每回合最多借用一次计划内的独立移动核对站位。买卖、装备和余额仍需对应回执或画面证据。
- 选奖时等待居中的「轮到你选」动画消失。只在本人轮次选择可定位的卡，用新画面找确认按钮，按本人回执记录实选结果。
- 满整备区晋升时，核实到干员、精英或装备变化会更新记录后重新决策。证据不足就跳过该槽，避免反复点名或误卖。
- 抓包购买等待期间，核对待付款画面。回合、卡位、名字、原价和余额都吻合时才补一次确认。已成交不会再买一次。
- 支持精锐「一次性促销券」的六选二。领取第一件后重新读取剩余装备和实际位置，再选第二件。
- 部署干员后，若整备区出现与本体共用编号的召唤物，会按目标格、朝向和单位身份核对上场结果，减少误报超时和反复查名。
- 第 14、15 回合按切场动画等待商店稳定。部署卡在暗色朝向轮盘时，连续两帧核对后只补滑原目标格，不重复拖人。动作是否生效仍要看回执或复核证据。
- 抓包补位干员按画面名核对、按原棋子名交给模型。未收录的新干员仍会拦截。联机 OCR 恢复时优先保留本人当前回合血量。
- 提供原生 Python 和 Node.js 两种抓包通道。Npcap 驱动需单独安装，也可直接用管理员入口选择 ETW。

## 从旧版升级

安装版和免安装版都建议使用新目录。请保留旧版和自己的预设，不要用旧包的模型目录覆盖新包。此版本已包含此前 MuMu 修复，无需另装覆盖包。

- MuMu 建议先用「自动」。如果能看见棋盘却点不动，先确认游戏在前台、没有广告遮挡，再停止任务，切换到「原生 ADB（兼容模式）」。
- 在「设备与偏好 → 战斗推演摆位」开启或关闭「深度思考」。默认开启。AlphaArk 原版、兜底 V2 与 V2.3、幻雨和 MetaV3 等支持此功能的模型在普通回合使用。自动档单人深入、联机快速。也可指定快速（40 次 / 1 秒）、均衡（160 次 / 4 秒）或深入（400 次 / 10 秒）。次数和时间均为上限，联机可推演至整备结束。
- 「设备与偏好 → 准备前复核」默认设为 60%。仅用可执行的候选动作计算准备占比。AlphaArk 系列模型想结束采购且该动作的占比低于门槛时，会按原排名执行下一个可用动作，包括买卖、刷新和撤回。每步重新判断，单回合不限次数。达到门槛或没有其他可用动作时照常准备。联机不为点准备提前停手，到时游戏自动开战。选择「关」可恢复模型原排序。

## 选择感知模式

| 用途 | 操作 |
| --- | --- |
| 只用画面识别 | 普通启动并选「OCR 识图」，无需抓包权限。 |
| 已安装 Npcap | 选「抓包加速」→「Npcap」。显示「允许普通权限启动」时可直接试用。 |
| 使用 Windows ETW | 运行 `启动桌面端控制台(管理员·抓包推荐).bat` 并确认系统授权，再选「ETW 全网卡」。 |
| 数据过期或通道异常 | 查看日志和「重检」结果，检查网卡和权限，必要时切回 OCR。 |

「抓包加速」默认使用原生后端。「自动」可能请求管理员授权。仅在已获授权的设备上使用。后台数据可能先于画面到达，休整切场时会等待商店显示。
{node_note}
### 作战台

选择单人或联机模式、开局策略和地图后，按需开启「自动连打」，再启动自动托管。开局策略选「自动」时，连打优先沿用上局实选，找不到或被占用时照常选备选。手选和联机自定义顺位优先。手选后还可勾选锁定。

实时日志是主视图。按 `/` 搜索内容和时间，选「结算」回看连打结果，上滚暂停跟随。点「回到最新」或新日志提示恢复跟随。清屏只影响当前窗口，可在最近 800 条记录内恢复。

点顶部「悬浮窗」查看棋盘，点日志下方「实机画面」「人工接管」「局内详情」打开相应工具。「预设」「校准」「纠错」各自独立成页。

悬浮窗支持 `Ctrl+Shift+O` 显隐和 `Ctrl+Shift+L` 切换鼠标穿透。第 14、15 回合可在解锁工具条上切换「方位自动 / 我在右侧 / 我在左侧」，换回合重置，仅影响显示。联机纯抓包缺少方位信息时，悬浮窗只在显示中低频读取前台游戏窗口，识别右侧蓝色终点，不保存或上传画面。

「人工接管」中的「遇障强制继续」和「识别不清时点详情栏查名」默认开启。抓包回执超时后，助手会核对当前回合、卡位和资金。有明确干员时会点开详情查名。操作已经生效就不重复执行。画面已确认但抓包仍未同步时，本回合交给 OCR，后续回合资料同步后恢复抓包。

强制继续开启时，助手会跳过无法确认的操作。连续两帧确认就绪条件后，可能直接保留当前阵容开战，剩余金币可能没有花完。遇到遮挡、触控中断或回合不明时等待恢复。你仍可手动暂停、停止，或选择每回合就绪前暂停。需要严格复核时可关闭强制继续。

## 内置模型

1. **`AlphaArk · 原版（单人/联机通用）`（`alphaark`，推荐首选）**：原版经济 `{aa_econ}`、摆位生成 `{aa_placement}`、评分 `{aa_scorer}`，已解除复奏锁定并支持全 61 策略。
2. **`AlphaArk · 原版稳态低换位版`（`alphaark_stable`，护眼省时推荐）**：将当前阵型纳入评分，减少互换和转向。具体版本见模型卡片和该模型目录的 README.md。
3. **`AlphaArk · 血狼电表倒转超叠版`（`alphaark_bloodwolf`）**：P2 速杀超叠引擎（观测上限 999 层、全策略直跑），512 局配对盲测 R14 92.2% / R15 85.4% / 双电表均值 209.7 层。
4. **MetaV3 与 AlphaArk 衍生版**。MetaV3 上限版和兜底版可分别选用，衍生版以实际安装的模型为准。
5. **2 套纯规则零权重脚本**：**奈奈纯规则脚本** 与 **gpt6.3Astra规则脚本**。

## 开源出处、隐私与非商业声明

- **上游 AI 引擎与权重出处**：[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/tree/{aa_commit})（[{aa_econ} Release](https://github.com/Archettto/alpha-ark/releases/tag/{aa_econ})）与 [sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)。
- **协议与非商业声明**：
  - AlphaArk 原模型权重采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可，**未经另行授权不得商用这些权重或以收费方式分发**。
  - 修改后的推理引擎代码按 GPL-3.0-or-later 提供，对应源码包随附于 `stronghold_maa/models/alphaark/AlphaArk-source.zip`、`alphaark_stable/stable-engine-patch-source.zip` 与 `alphaark_bloodwolf/multiband-engine-patch-source.zip`；原生只读抓包器源码位于 `stronghold_maa/native/stronghold_cap/ak-cap.c`（参考开源项目 [arknights-live](https://github.com/c-x-b/arknights-live) 的只读捕获与悬浮窗理念）；其余上游依赖源码与声明见 `stronghold_maa/models/alphaark/licenses/`。
  - 所有本地服务仅监听本机回环地址 `127.0.0.1`，绝不上传截图、日志或账号信息；本版本未经任何原作者或游戏官方背书，游戏素材版权归原权利人所有。
"""
    node_note = ""
    if bundled_node:
        node_note = """
### 内置 Node.js 实验抓包

在「抓包加速」中选择「Node.js · 实验」，再选择自动、ETW 或 Npcap。重启任务后生效。
默认后端仍是「原生 · Python」。使用内置 Node.js 无需另装运行时或 npm。ETW 请用管理员入口，Npcap 驱动需另装。
实验后端用于实机，缺少新鲜数据时使用 OCR。需要原生回执复核、自定义源或离线回放时请选择原生后端。

组件源码和构建说明见 `stronghold_maa/packet_sidecar/sidecar-source.zip` 与同目录的 `NOTICE.md`。
Node.js 的原始许可见 `runtime/node/LICENSE`。
"""
    elif (stage_root / "stronghold_maa" / "packet_sidecar" / "dist" / "sidecar.cjs").is_file():
        node_note = """
**本地试用包**已附带可选的抓包组件和数据。仅供本地验证，请勿直接上传发布。
装有 Node.js 20 或更高版本时，可在「抓包加速」选「Node.js · 实验」，再选「Npcap」或「ETW 全网卡」。
组件齐全只表示找到了本地文件，实际接入以对局日志为准。切换后端在下次启动任务时生效。
自定义源和离线回放请用原生后端。组件来源及许可见 `stronghold_maa/packet_sidecar/NOTICE.md`。
"""
    extra_entries = []
    for folder, label in (
        ("unified_metav3", "MetaV3 血狼版（上限）保留原 MetaV3 权重。"),
        ("unified_metav3/carry_v61", "MetaV3 兜底版 V6.1 使用 IT24，推荐搭配复奏或阿米娅。"),
        ("alphaark_carry_v23", "四策略兜底 V2.3 IT64 使用独立的 999 层经济与摆位权重，推荐复奏、阿米娅、私募基金、重点监护。"),
        ("alphaark_carry_v2", "AlphaArk 原版999层兜底V2 使用 IT20 经济及摆位权重，采用原生 GELU 双网。"),
        ("alphaark_rain_hs5", "幻雨之秋高叠层 999 使用 hs-iter5 经济权重和原版摆位。"),
    ):
        if (stage_root / "stronghold_maa" / "models" / folder).is_dir():
            extra_entries.append(f"- {label}目录为 `{folder}`。")
    if extra_entries:
        extras = "### 可单独选择的模型\n\n" + "\n".join(extra_entries)
        guide = guide.replace("## 内置模型\n", "## 内置模型\n\n" + extras + "\n\n### 其他模型\n", 1)
    guide = guide.format(app_version=FULL_EXPERIENCE_VERSION, node_note=node_note,
                         **_alphaark_release(stage_root / "stronghold_maa"))
    (stage_root / "使用说明.md").write_text(guide, encoding="utf-8", newline="\n")


def _stage_portable_python(stage_root: Path, *, include_pyside6: bool = False) -> None:
    rt_desc = "完整便携 Python + PySide6/WebEngine 运行时" if include_pyside6 else "隔离脱敏的便携 Python 运行时"
    print(f"[2/5] 正在组装{rt_desc}...", flush=True)
    py_base = Path(sys.base_prefix).resolve()
    py_dst = stage_root / "runtime" / "python"
    py_dst.mkdir(parents=True, exist_ok=True)

    # 1. 核心可执行文件与主 DLL
    for fname in PYTHON_ROOT_FILES:
        _copy_file(py_base / fname, py_dst / fname)

    # 2. DLLs 目录（剔除 Tcl/Tk、调试符号与运行期日志）
    _copy_tree_filtered(
        py_base / "DLLs",
        py_dst / "DLLs",
        skip_file=lambda f: (
            f.suffix.lower() == ".pdb"
            or _is_log_file(f)
            or f.name.lower().startswith(("tcl", "tk", "_tkinter"))
        ),
    )

    # 3. 标准库 Lib 目录（剔除测试、文档、Tk/IDLE、ensurepip、字节码缓存与运行期日志）
    _copy_tree_filtered(
        py_base / "Lib",
        py_dst / "Lib",
        skip_dir=lambda d: d.name in PYTHON_LIB_EXCLUDE_DIRS,
        skip_file=lambda f: f.suffix.lower() in (".pyc", ".pyo") or _is_log_file(f),
    )

    # 4. 按 importlib.metadata 精确白名单拷贝运行时包
    sp_src = py_base / "Lib" / "site-packages"
    sp_dst = py_dst / "Lib" / "site-packages"
    sp_dst.mkdir(parents=True, exist_ok=True)

    dist_names = RUNTIME_DIST_NAMES + (PYSIDE6_RUNTIME_DIST_NAMES if include_pyside6 else ())
    top_entries: set[str] = set()
    for dist_name in dist_names:
        dist = md.distribution(dist_name)
        for rel_file in (dist.files or []):
            parts = Path(rel_file).parts
            if not parts:
                continue
            top = parts[0]
            # 严禁拷贝逃逸到 Scripts/ 的 .. 条目（其中 .exe 往往嵌有本机绝对路径）
            if top == ".." or top.lower() == "scripts":
                continue
            top_entries.add(top)

    for top in sorted(top_entries):
        src_entry = sp_src / top
        dst_entry = sp_dst / top
        if not src_entry.exists():
            continue
        if src_entry.is_file():
            if src_entry.suffix.lower() in (".pyc", ".pyo") or _is_log_file(src_entry):
                continue
            _copy_file(src_entry, dst_entry)
        else:
            is_dist_info = top.endswith(".dist-info")
            is_pyside_tree = top.lower() in ("pyside6", "shiboken6")
            _copy_tree_filtered(
                src_entry,
                dst_entry,
                skip_dir=lambda d, _ps=is_pyside_tree: (
                    d.name in ("__pycache__", ".pytest_cache")
                    or (_ps and d.name.lower() in PYSIDE6_SKIP_DIRS)
                ),
                skip_file=lambda f, _di=is_dist_info, _ps=is_pyside_tree: (
                    f.suffix.lower() in (".pyc", ".pyo", ".pdb")
                    or _is_log_file(f)
                    or (_di and f.name in DIST_INFO_SKIP_FILES)
                    or (_ps and (f.suffix.lower() == ".pyi" or f.name.lower() in PYSIDE6_SKIP_EXES))
                ),
            )

    # 5. 写入 python314._pth：启用隔离模式并显式声明项目模块搜索路径
    py_ver_tag = f"python{sys.version_info.major}{sys.version_info.minor}"
    pth_content = "\n".join([
        "../../.",
        "../../stronghold_maa",
        "../../stronghold_rl_ai",
        "Lib",
        "DLLs",
        "Lib/site-packages",
        "import site",
        "",
    ])
    (py_dst / f"{py_ver_tag}._pth").write_text(pth_content, encoding="utf-8", newline="\n")


def _sanitize_staged_files(stage_root: Path, *, keep_coop: bool = False) -> None:
    mode_desc = "默认模型修正与彻底匿名脱敏（保留单人/联机通用入口）" if keep_coop else "去联机、默认模型修正与彻底匿名脱敏"
    print(f"[3/5] 正在对副本执行{mode_desc}...", flush=True)

    # 1. nana_placement/adapter.py
    p = stage_root / "nana_placement" / "adapter.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        'for cand in (here.parent / "stronghold_rl_ai", Path(r"D:\\stronghold_rl_ai")):',
        'for cand in (here.parent / "stronghold_rl_ai",):',
        "adapter.py 去除 D 盘回退路径",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    # 2. nana_placement/full_rule_agent.py
    p = stage_root / "nana_placement" / "full_rule_agent.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        'for _cand_rl in (_WORKSPACE / "stronghold_rl_ai", Path(r"D:\\stronghold_rl_ai")):',
        'for _cand_rl in (_WORKSPACE / "stronghold_rl_ai",):',
        "full_rule_agent.py 去除 D 盘回退路径",
    )
    txt = _replace_at_least(
        txt,
        "经 5090 严格盲测验证的",
        "经离线严格盲测验证的",
        2,
        "full_rule_agent.py 清除 5090 备注",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    # 3. nana_placement/placer.py
    p = stage_root / "nana_placement" / "placer.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        'for cand in (here.parent / "stronghold_rl_ai", Path(r"D:\\stronghold_rl_ai")):',
        'for cand in (here.parent / "stronghold_rl_ai",):',
        "placer.py 去除 D 盘回退路径",
    )
    txt = _replace_once(
        txt,
        "经 5090 消融验证：",
        "经离线消融验证：",
        "placer.py 清除 5090 备注",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    # 4. stronghold_maa/agent/onnx_brain.py 与 alphaark_policy.py
    p = stage_root / "stronghold_maa" / "agent" / "onnx_brain.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        "推理 5090 训练好的",
        "推理离线训练好的",
        "onnx_brain.py 清除 5090 备注",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    p_aa = stage_root / "stronghold_maa" / "agent" / "alphaark_policy.py"
    txt_aa = p_aa.read_text(encoding="utf-8")
    if "（5090 256 局 " in txt_aa:
        txt_aa = _replace_once(
            txt_aa,
            "（5090 256 局 ",
            "（离线 256 局 ",
            "alphaark_policy.py 清除 5090 备注",
        )
        p_aa.write_text(txt_aa, encoding="utf-8", newline="\n")

    # 5. stronghold_maa/agent/vision.py（清理社区参考注释以达到最高匿名度）
    p = stage_root / "stronghold_maa" / "agent" / "vision.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        "（融合 MaaAutoReverse & StrongholdAssistant 实机总结；",
        "（融合社区实机识别总结；",
        "vision.py L206 注释脱敏",
    )
    txt = _replace_once(
        txt,
        "（严禁运行时读取 StrongholdAssistant/ 目录）。",
        "（严禁运行时读取外部目录）。",
        "vision.py L3216 注释脱敏",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    # 6. stronghold_maa/web_ui.py（禁用旧 models/coop 路径 + 移除远端同步 + 默认模型回退 + 端口冲突自动切换）
    p = stage_root / "stronghold_maa" / "web_ui.py"
    txt = p.read_text(encoding="utf-8")
    if "5090 256 局配对盲测：" in txt:
        txt = _replace_once(
            txt,
            "5090 256 局配对盲测：",
            "256 局配对盲测：",
            "web_ui.py 清除稳态版描述中的 5090 字样",
        )

    # Source checkouts include the public URL. Portable builds keep the anonymous free-use notice.
    txt = _replace_once(
        txt,
        '项目发布页 https://github.com/bluenight258/arknights-stronghold-ai/releases',
        ('PR16 本地验收版，请用随附的 .sha256 文件核对压缩包。'
         if (stage_root / "stronghold_maa" / "packet_sidecar" / "dist" / "sidecar.cjs").is_file()
         else '请对照项目发布页核验下载包的 SHA-256。'),
        "web_ui.py 便携版保留免费提示并去除账号",
    )

    # 6a. 清空旧联机模型目录常量（兼容已清空或非空两种源码态）
    coop_cat_re = re.compile(
        r"COOP_MODEL_DISPLAY_CATALOG:\s*dict\[str,\s*dict\[str,\s*Any\]\]\s*=\s*\{.*?\n\}\n",
        re.S,
    )
    if not coop_cat_re.search(txt):
        raise RuntimeError("web_ui.py 未找到 COOP_MODEL_DISPLAY_CATALOG 定义")
    txt = coop_cat_re.sub("COOP_MODEL_DISPLAY_CATALOG: dict[str, dict[str, Any]] = {}\n", txt, count=1)

    # 6b. 禁用 pivot_coop 与旧 models/coop 白名单路由；纯单人包额外清空 list_coop_models
    txt = _replace_once(
        txt,
        '''    _VIRTUAL_PIVOT_LABELS: dict[str, str] = {
        "pivot_coop": "动态转型接力（先规则等核 → 4人叠层AI）",
        "pivot_solo": "动态转型接力（先规则等核 → 单人V7 AI）",
    }''',
        '''    _VIRTUAL_PIVOT_LABELS: dict[str, str] = {
        "pivot_solo": "动态转型接力（先规则等核 → 单人V7 AI）",
    }''',
        "web_ui.py 移除 pivot_coop",
    )
    txt = _replace_once(
        txt,
        '''        elif len(parts) == 3 and parts[0] == "models" and parts[1] == "coop":
            sub_dir = "models/coop"
            fname = parts[2]''',
        '''        elif len(parts) == 3 and parts[0] == "models" and parts[1] == "coop":
            return None''',
        "web_ui.py 拒绝旧 models/coop 模型路径",
    )
    if not keep_coop:
        txt = _replace_once(
            txt,
            '''    def list_coop_models(self) -> list[dict[str, Any]]:
        return self._models_for_mode("coop")''',
            '''    def list_coop_models(self) -> list[dict[str, Any]]:
        """单人便携版不启用联机模型目录，固定返回空列表。"""
        return []''',
            "web_ui.py list_coop_models 固定空列表",
        )

    # 6c. 彻底移除 sync_model_from_5090 方法与内部训练机路径表
    sync_re = re.compile(
        r"    def sync_model_from_5090\(self\) -> tuple\[bool, str\]:.*?return True, \"已开始从训练机同步 ONNX 模型\"\n",
        re.S,
    )
    if not sync_re.search(txt):
        raise RuntimeError("web_ui.py 未找到 sync_model_from_5090 方法块")
    txt = sync_re.sub(
        '    def sync_model_disabled(self) -> tuple[bool, str]:\n'
        '        return False, "便携离线版未启用远端模型同步"\n',
        txt,
        count=1,
    )
    txt = _replace_once(
        txt,
        '''                if path == "/api/sync-model":
                    ok, msg = ctrl.sync_model_from_5090()
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                    return''',
        '''                if path == "/api/sync-model":
                    self._send_json({"ok": False, "message": "便携离线版未启用远端模型同步"}, HTTPStatus.NOT_FOUND)
                    return''',
        "web_ui.py 禁用 /api/sync-model 路由",
    )

    # 6d. main() 增加端口冲突自动回退并输出真实端口 URL
    txt = _replace_once(
        txt,
        '''    ctrl = StrongholdWebController()  # 只在启动任务时按前端选项清空记忆
    server = create_server(args.host, args.port, controller=ctrl)
    atexit.register(lambda: server.controller.stop_task())  # type: ignore[attr-defined]
    url = f"http://{args.host}:{args.port}/"''',
        '''    import errno as _errno
    ctrl = StrongholdWebController()  # 只在启动任务时按前端选项清空记忆
    try:
        server = create_server(args.host, args.port, controller=ctrl)
    except OSError as exc:
        if exc.errno not in (_errno.EADDRINUSE, _errno.EACCES):
            raise
        server = create_server(args.host, 0, controller=ctrl)
        print(f"[提示] 端口 {args.port} 已被占用，已自动切换至端口 {server.server_address[1]}。", flush=True)
    atexit.register(lambda: server.controller.stop_task())  # type: ignore[attr-defined]
    actual_port = int(server.server_address[1])
    url = f"http://{args.host}:{actual_port}/"''',
        "web_ui.py main() 端口冲突回退",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")

    # Use the native ID only when its engine was actually included. A fresh
    # on-demand app must prompt for a selection, never fall back to an old policy.
    maa = stage_root / "stronghold_maa"
    if (maa / "models" / "alphaark" / "manifest.json").is_file():
        cli = maa / "run_live.py"
        txt = cli.read_text(encoding="utf-8")
        txt = _replace_once(txt, '    model_path: str = "models/best.onnx",',
                            '    model_path: str = "alphaark",', "原生版 run_live 默认模型")
        txt = _replace_once(
            txt,
            '        default="models/best.onnx",\n'
            '        help="ONNX 模型路径（支持十阵营 V7 如 models/ursus_v7_grid.onnx、models/best.onnx 或 auto 按Ban自动路由）",',
            '        default="alphaark",\n        help="模型标识，默认为 alphaark",',
            "原生版 CLI 默认模型",
        )
        cli.write_text(txt, encoding="utf-8", newline="\n")

        interface = maa / "interface.json"
        txt = _replace_at_least(interface.read_text(encoding="utf-8"), '"models/best.onnx"',
                                '"alphaark"', 1, "原生版接口默认模型")
        interface.write_text(txt, encoding="utf-8", newline="\n")

    # 9. stronghold_maa/ui/index.html（仅纯单人包隐藏联机分区；完整通用包保留单人/联机切换）
    if not keep_coop:
        p = stage_root / "stronghold_maa" / "ui" / "index.html"
        txt = p.read_text(encoding="utf-8")
        txt = _replace_once(
            txt,
            '<div class="brain-zone-switch" id="brainZoneSwitch" role="group" aria-label="对局模式">',
            '<div class="brain-zone-switch" id="brainZoneSwitch" role="group" aria-label="对局模式" style="display:none">',
            "index.html 隐藏 brainZoneSwitch",
        )
        txt = _replace_once(
            txt,
            '<label id="lblModelSelect" for="selModel">通用 AI 模型</label>',
            '<label id="lblModelSelect" for="selModel">单人模型</label>',
            "index.html 修改单人模型标签",
        )
        txt = _replace_once(
            txt,
            '<div class="dock-coop-sec" id="coopCompareSection">',
            '<div class="dock-coop-sec" id="coopCompareSection" style="display:none">',
            "index.html 隐藏 coopCompareSection",
        )
        # 通过页面能力标识启用单人限制。模型列表和分区切换共用前端校验。
        txt = _replace_once(
            txt, "<body>", '<body data-solo-package="true">', "index.html 启用单人便携版",
        )
        p.write_text(txt, encoding="utf-8", newline="\n")

    # 10. live_log_visualizer/server.py 增加端口冲突自动回退
    p = stage_root / "live_log_visualizer" / "server.py"
    txt = p.read_text(encoding="utf-8")
    txt = _replace_once(
        txt,
        '    srv = create_server(repo_root, host=args.host, port=args.port)',
        '''    import errno as _errno
    try:
        srv = create_server(repo_root, host=args.host, port=args.port)
    except OSError as exc:
        if exc.errno not in (_errno.EADDRINUSE, _errno.EACCES):
            raise
        srv = create_server(repo_root, host=args.host, port=0)
        print(f"[提示] 端口 {args.port} 已被占用，已自动切换至端口 {srv.server_address[1]}。", flush=True)''',
        "live_log_visualizer/server.py 端口冲突回退",
    )
    p.write_text(txt, encoding="utf-8", newline="\n")


def _write_launchers_and_docs(stage_root: Path) -> None:
    print("[4/5] 正在生成中文一键启动脚本与匿名使用说明...", flush=True)

    bat_console = (
        "@echo off\r\n"
        "cd /d \"%~dp0\"\r\n"
        "chcp 65001 >nul\r\n"
        "set PYTHONUTF8=1\r\n"
        "set PYTHONIOENCODING=utf-8\r\n"
        "set PYTHONNOUSERSITE=1\r\n"
        "set PYTHONDONTWRITEBYTECODE=1\r\n"
        "title 卫戍协议单人实机控制台\r\n"
        "set \"PY_EXE=%~dp0runtime\\python\\python.exe\"\r\n"
        "if not exist \"%PY_EXE%\" (\r\n"
        "  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n"
        "  pause\r\n"
        "  exit /b 1\r\n"
        ")\r\n"
        "echo [卫戍协议] 正在启动本地实机控制台（自动打开浏览器）...\r\n"
        "\"%PY_EXE%\" -X utf8 -s -E \"%~dp0stronghold_maa\\web_ui.py\" %*\r\n"
        "if errorlevel 1 pause\r\n"
    )
    (stage_root / "启动实机控制台.bat").write_bytes(bat_console.encode("utf-8"))

    bat_viz = (
        "@echo off\r\n"
        "cd /d \"%~dp0\"\r\n"
        "chcp 65001 >nul\r\n"
        "set PYTHONUTF8=1\r\n"
        "set PYTHONIOENCODING=utf-8\r\n"
        "set PYTHONNOUSERSITE=1\r\n"
        "set PYTHONDONTWRITEBYTECODE=1\r\n"
        "title 卫戍协议实机日志可视化演示台\r\n"
        "set \"PY_EXE=%~dp0runtime\\python\\python.exe\"\r\n"
        "if not exist \"%PY_EXE%\" (\r\n"
        "  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n"
        "  pause\r\n"
        "  exit /b 1\r\n"
        ")\r\n"
        "echo [日志可视化] 正在启动本地演示台（自动打开浏览器）...\r\n"
        "\"%PY_EXE%\" -X utf8 -s -E -m live_log_visualizer.server --port 8785 %*\r\n"
        "if errorlevel 1 pause\r\n"
    )
    (stage_root / "启动日志可视化演示.bat").write_bytes(bat_viz.encode("utf-8"))

    bat_cli = (
        "@echo off\r\n"
        "cd /d \"%~dp0\"\r\n"
        "chcp 65001 >nul\r\n"
        "set PYTHONUTF8=1\r\n"
        "set PYTHONIOENCODING=utf-8\r\n"
        "set PYTHONNOUSERSITE=1\r\n"
        "set PYTHONDONTWRITEBYTECODE=1\r\n"
        "title 卫戍协议单人实机命令行\r\n"
        "set \"PY_EXE=%~dp0runtime\\python\\python.exe\"\r\n"
        "if not exist \"%PY_EXE%\" (\r\n"
        "  echo [错误] 未找到内置便携 Python，请先完整解压压缩包后再双击运行！\r\n"
        "  pause\r\n"
        "  exit /b 1\r\n"
        ")\r\n"
        "if \"%~1\"==\"\" (\r\n"
        "  echo [命令行模式] 未传入参数，默认执行设备与画面自检（--mode check）。\r\n"
        "  echo 如需查看全部参数，请在终端执行：启动命令行模式.bat --help\r\n"
        "  \"%PY_EXE%\" -X utf8 -s -E \"%~dp0stronghold_maa\\run_live.py\" --mode check\r\n"
        "  pause\r\n"
        "  exit /b %errorlevel%\r\n"
        ")\r\n"
        "\"%PY_EXE%\" -X utf8 -s -E \"%~dp0stronghold_maa\\run_live.py\" %*\r\n"
    )
    (stage_root / "启动命令行模式.bat").write_bytes(bat_cli.encode("utf-8"))

    readme = """# 卫戍协议单人实机助手（Windows 绿色便携版）

本版本已内置精简隔离版 Python 运行环境、MaaFramework、ONNX Runtime、PP-OCRv4 识别模型、干员头像库与单人决策引擎，**无需安装 Python 或配置环境，解压后即可直接运行**。

## 一、首次使用步骤

1. **请先完整解压**：将本压缩包完整解压到本地文件夹（例如 `D:\\Games\\StrongholdAI`），**切勿**在压缩软件预览窗口内直接双击 `.bat`。
2. **启动游戏或模拟器**：支持 MuMu 12、雷电 9（请开启本地 ADB 调试）、通用 ADB 模拟器或 PC 官服窗口。
3. **双击启动入口**：
   - **`启动实机控制台.bat`（推荐）**：启动本机控制服务并自动打开系统默认浏览器（默认 `http://127.0.0.1:8765/`，端口冲突时会自动切换）。
   - **`启动日志可视化演示.bat`**：打开本机实机日志与棋盘回放演示台（默认 `http://127.0.0.1:8785/`），可复盘本机对局日志或手动导入 `.log` 文件。
   - **`启动命令行模式.bat`**：面向高级用户的 CLI 入口，支持 `--mode check / dry / single / auto`、`--brain nana / astra / onnx` 等参数。

## 二、内置单人决策引擎说明

在实机控制台左侧「推理引擎」中可自由切换：

- **奈奈纯规则脚本（推荐单人 20 难）**：纯确定性规则全接管与联合摆位，无需神经网络权重，支持自定义预设锁位与避开阵营。
- **gpt6.3Astra规则脚本**：纯规则试摆与决策脚本，同样无需神经网络权重。
- **模型库**。本包不预装决策权重。在「模型库 → 检查更新」安装并选用一个支持单人玩法的模型，或使用「本地导入」添加可信的 .shmodel 或 ONNX 文件。

## 三、本地隐私与安全说明

- 本工具所有 Web 服务**仅监听本机回环地址 `127.0.0.1`**，不向外部服务器上传截图、日志或账号信息，模型库启动时及窗口可见期间每 30 分钟检查 GitHub 的公开目录，失败后 5 分钟重试。设置 `STRONGHOLD_OFFLINE=1` 可关闭自动检查。权重按需手动安装。
- 运行中产生的截图、对局日志、自定义预设与 ROI 校准仅保存在本地 `stronghold_maa/debug/` 与 `stronghold_maa/presets/` 目录，可在控制台随时一键清理缓存。

## 四、常见问题

- **首次打开日志可视化提示无对局**：因为分发包不包含任何历史运行日志，请先使用实机控制台运行一局或点击页面上传按钮导入 `.log` 日志文件。
- **找不到模拟器设备**：确认模拟器已开启 ADB 调试，在控制台右上角「设备与偏好 → 设备连接」切换对应设备类型后点击「扫描设备」并执行「画面自检」。
- **端口被占用**：控制台与日志可视化均已内置端口自动回退，如默认端口被占用会自动分配空闲端口并自动打开浏览器。
"""
    (stage_root / "使用说明.md").write_text(readme, encoding="utf-8", newline="\n")


# Keep editable sources beside the generated workbench files. Do not copy
# node_modules, development settings, local builds or other unlisted files.
_FRONTEND_SOURCE = (
    "README.md", "package.json", "package-lock.json", "tsconfig.json", "vite.config.mjs",
    "src/Icon.vue", "src/LogConsole.vue", "src/LogLine.vue", "src/SessionStatus.vue",
    "src/index.ts", "src/logs.ts", "src/status.ts", "src/store.ts", "src/workbench.css",
    "tests/logs.test.mjs",
)


def _stage_licenses_and_sources(repo_root: Path, stage_root: Path) -> None:
    """在各版本说明生成后，统一附上许可、署名和作战台源码。"""
    for name in ("LICENSE", "NOTICE.md", "LICENSES/GPL-3.0.txt"):
        _copy_file(repo_root / name, stage_root / name)
    frontend = Path("stronghold_maa/frontend")
    for name in _FRONTEND_SOURCE:
        _copy_file(repo_root / frontend / name, stage_root / frontend / name)

    with (stage_root / "使用说明.md").open("a", encoding="utf-8", newline="\n") as guide:
        guide.write(
            "\n## 许可与源码\n\n"
            "本工具免费提供，无需付费激活。项目原创代码采用 [AGPL-3.0-only](LICENSE)。"
            "上游 GPL 代码保留[原许可](LICENSES/GPL-3.0.txt)。"
            "AlphaArk 原版模型权重和评测报告另受 CC BY-NC 4.0 限制，未经授权不得商用。"
            "详见[许可与署名](NOTICE.md)。\n\n"
            "程序目录内含 Python 源码。可编辑的网页组件和构建步骤见"
            "[作战台前端](stronghold_maa/frontend/README.md)。"
            "分发可执行文件时须按适用许可提供该版本的对应源码和必要的构建脚本。\n"
        )


def _pack_zip_and_sha256(stage_parent: Path, out_zip: Path, package: str = PACKAGE_DIR_NAME) -> tuple[int, str]:
    print(f"[5/5] 正在压缩生成便携包：{out_zip.name} ...", flush=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    pkg_dir = stage_parent / package
    file_count = 0

    with zipfile.ZipFile(out_zip, mode="w", allowZip64=True) as zf:
        zf.comment = b""
        # 显式写入空目录（debug / presets）确保解压后直接就绪
        for empty_rel in (
            f"{package}/stronghold_maa/debug/",
            f"{package}/stronghold_maa/presets/",
        ):
            zi = zipfile.ZipInfo(empty_rel, date_time=NEUTRAL_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = (0o40755 << 16) | 0x10
            zf.writestr(zi, b"")

        for item in sorted(pkg_dir.rglob("*")):
            if item.is_dir() or _is_log_file(item):
                continue
            arcname = item.relative_to(stage_parent).as_posix()
            ext = item.suffix.lower()
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".npz"):
                ctype = zipfile.ZIP_STORED
                clevel = None
            elif ext == ".onnx":
                ctype = zipfile.ZIP_DEFLATED
                clevel = 1
            else:
                ctype = zipfile.ZIP_DEFLATED
                clevel = 6
            zi = zipfile.ZipInfo(arcname, date_time=NEUTRAL_ZIP_TIME)
            zi.compress_type = ctype
            zi.external_attr = 0o100644 << 16
            data = item.read_bytes()
            if clevel is not None:
                zf.writestr(zi, data, compress_type=ctype, compresslevel=clevel)
            else:
                zf.writestr(zi, data, compress_type=ctype)
            file_count += 1

    # 计算 SHA-256（仅记录纯文件名，不写本机绝对路径）
    h = hashlib.sha256()
    with out_zip.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    sha_path = out_zip.with_name(out_zip.name + ".sha256")
    sha_path.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8", newline="\n")
    return file_count, digest


def audit_release_zip(
    zip_path: Path,
    package: str = PACKAGE_DIR_NAME,
    *,
    allow_desktop: bool = False,
) -> dict[str, int]:
    """对最终压缩包执行全量文件名、文本内容、元数据与二进制隐私审计。"""
    print(f"[审计] 正在全量扫描压缩包隐私与安全红线：{zip_path.name} ...", flush=True)
    violations: list[str] = []
    scanned_text = 0
    scanned_onnx = 0
    total_entries = 0
    forbidden_tokens = tuple(
        tok for tok in FORBIDDEN_PATH_TOKENS if not (allow_desktop and tok == "desktop_app.py")
    )

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        if zf.comment:
            violations.append(f"zip comment 非空：{zf.comment!r}")
        for info in zf.infolist():
            total_entries += 1
            name = info.filename
            low = "/" + name.lower()

            # 1. 路径红线检查
            if "/stronghold_maa/model_library/" in low or low.endswith((".shmodel", ".sqlite3")):
                violations.append(f"禁止分发本地模型库或私人模型包：{name}")
            if package == ON_DEMAND_DIR and "/stronghold_maa/models/" in low:
                violations.append(f"按需版不能内置决策模型：{name}")
            if not name.startswith(f"{package}/"):
                violations.append(f"顶层目录不规范：{name}")
            if info.date_time != NEUTRAL_ZIP_TIME:
                violations.append(f"时间戳未规范化：{name} -> {info.date_time}")
            for tok in forbidden_tokens:
                if tok in low:
                    violations.append(f"命中禁用路径 [{tok}]：{name}")
            if "/stronghold_maa/debug/" in low and not name.endswith("/"):
                violations.append(f"debug 目录应为空，却包含文件：{name}")

            if name.endswith("/"):
                continue

            if _is_log_file(name):
                violations.append(f"命中禁用日志文件 [.log]：{name}")

            suffix = Path(name).suffix.lower()
            is_dist_meta = ".dist-info/" in name

            # 2. 文本与元数据内容红线检查
            if suffix in TEXT_AUDIT_EXTS or is_dist_meta or Path(name).name == "LICENSE":
                scanned_text += 1
                raw = zf.read(info)
                txt = raw.decode("utf-8", errors="ignore")
                if name == f"{package}/stronghold_maa/agent/model_catalog.py":
                    # One reviewed public origin for opt-in model sync. Any other
                    # account, URL or workspace reference still fails the audit.
                    txt = txt.replace('REPOSITORY = "bluenight258/arknights-stronghold-models"', "", 1)
                if name == f"{package}/stronghold_maa/agent/program_updates.py":
                    txt = txt.replace('REPOSITORY = "bluenight258/arknights-stronghold-ai"', "", 1)
                patterns = FORBIDDEN_TEXT_PATTERNS
                if not name.startswith(f"{package}/runtime/"):
                    patterns = patterns + PROJECT_ONLY_FORBIDDEN_PATTERNS
                for rule_name, pat in patterns:
                    m = pat.search(txt)
                    if m:
                        # Two byte-identical public AlphaArk tables contain a literal
                        # 5090.4 DPS value and the original relative upstream reference.
                        # A single changed byte or another path must fail the usual checks.
                        public_hashes: dict[tuple[str, str], str] = {}
                        for aa_model_dir in ("alphaark", "alphaark_stable", "alphaark_bloodwolf", "alphaark_damaztic",
                                             "unified_metav3", "unified_metav3/carry_v61", *_EXTRA_ALPHAARK_MODELS):
                            source = f"{package}/stronghold_maa/models/{aa_model_dir}/training/econ/versions/v3_1_1/"
                            public_hashes[(source + "cycle_dps2.json", "private_gpu_host")] = (
                                "b76fa6364b5332274355510998608b74a150ab8c796052e214324113a71e0e80"
                            )
                            public_hashes[(source + "map.json", "project_third_party_ref")] = (
                                "b6e8d3d77d892f64ba21e8766c5667330a78bca826d9761acf63da554c2502c4"
                            )
                        public_hash = public_hashes.get((name, rule_name))
                        if public_hash and hashlib.sha256(raw).hexdigest() == public_hash:
                            continue
                        snippet = txt[max(0, m.start() - 25): m.end() + 25].replace("\n", " ")
                        violations.append(f"文本命中 [{rule_name}] {name}: ...{snippet}...")

            # 3. ONNX 模型与原生抓包器二进制隐私抽检
            if suffix == ".onnx" or name.lower().endswith(("/stronghold_cap.exe", "/ak-cap.exe")):
                scanned_onnx += 1
                raw = zf.read(info)
                for needle in FORBIDDEN_ONNX_BYTES:
                    if needle in raw:
                        violations.append(f"二进制命中敏感串 {needle!r}：{name}")

    if violations:
        print(f"[审计失败] 共发现 {len(violations)} 处隐私/安全违规：", file=sys.stderr, flush=True)
        for v in violations[:40]:
            print(f"  - {v}", file=sys.stderr, flush=True)
        if len(violations) > 40:
            print(f"  ... 另有 {len(violations) - 40} 处未展开", file=sys.stderr, flush=True)
        raise SystemExit(2)

    print(
        f"[审计通过] 条目总数={total_entries} | 文本/元数据扫描={scanned_text} | "
        f"二进制扫描={scanned_onnx} | 违规=0",
        flush=True,
    )
    return {
        "total_entries": total_entries,
        "scanned_text": scanned_text,
        "scanned_onnx": scanned_onnx,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="构建匿名脱敏的实机便携压缩包")
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=None,
        help="输出压缩包路径",
    )
    parser.add_argument("--keep-staging", action="store_true", help="保留临时 staging 目录用于排查")
    parser.add_argument("--skip-audit", action="store_true", help="跳过隐私审计（不推荐）")
    parser.add_argument("--audit-only", action="store_true", help="仅对现有压缩包执行全量隐私审计")
    parser.add_argument("--alphaark", action="store_true", help="生成独立 AlphaArk 单人包")
    parser.add_argument("--complete", action="store_true", help="生成含 AlphaArk、MetaV3 与纯规则引擎的轻量浏览器便携包")
    parser.add_argument("--full-experience", action="store_true", help=f"生成 V{FULL_EXPERIENCE_VERSION} 全内容桌面体验版（含完整 PySide6 桌面端、透明悬浮窗、原生抓包器与全系列模型）")
    parser.add_argument("--on-demand", action="store_true", help="生成不附带决策模型的 Windows 桌面按需版")
    parser.add_argument("--local-node", action="store_true", help="仅供本地验证，附带已构建的 Node.js 辅助程序与固定版本数据，禁止用于自动发布")
    parser.add_argument("--node-release", type=Path, help="打包内置 Node.js，指定官方运行时 ZIP 与固定版本源码的父目录")
    args = parser.parse_args(argv)
    if args.node_release and (not args.full_experience or args.local_node):
        parser.error("--node-release 仅用于 --full-experience，不能与 --local-node 混用")
    if args.local_node and (not args.full_experience or not args.out_zip):
        parser.error("--local-node 仅用于 --full-experience 并需显式指定 --out-zip")

    desktop = args.full_experience or args.on_demand
    mode_flags = sum(bool(x) for x in (args.complete, args.alphaark, args.full_experience, args.on_demand))
    if mode_flags > 1:
        raise SystemExit("--full-experience、--complete、--alphaark 和 --on-demand 只能指定一项")

    if args.on_demand:
        package = ON_DEMAND_DIR
        default_zip = ON_DEMAND_ZIP
    elif args.full_experience:
        package = FULL_EXPERIENCE_DIR
        default_zip = FULL_EXPERIENCE_ZIP
    elif args.complete:
        package = COMPLETE_DIR
        default_zip = COMPLETE_ZIP
    elif args.alphaark:
        package = ALPHAARK_DIR
        default_zip = None if args.out_zip else ALPHAARK_ZIP.format(**_alphaark_release(repo_root / "stronghold_maa"))
    else:
        package = PACKAGE_DIR_NAME
        default_zip = DEFAULT_ZIP_NAME
    out_zip = (args.out_zip or repo_root / "dist" / default_zip).resolve()
    if args.audit_only:
        audit_release_zip(out_zip, package, allow_desktop=desktop)
        size_mb = out_zip.stat().st_size / (1024 * 1024)
        sha_path = out_zip.with_name(out_zip.name + ".sha256")
        digest = sha_path.read_text(encoding="utf-8").strip() if sha_path.is_file() else "(未生成)"
        print(f"[压缩包信息] {out_zip} ({size_mb:.2f} MB) | {digest}", flush=True)
        return 0
    staging_parent = Path(tempfile.mkdtemp(prefix="stronghold_portable_stage_"))
    stage_root = staging_parent / package
    stage_root.mkdir(parents=True, exist_ok=True)

    try:
        _stage_project_files(
            repo_root,
            stage_root,
            alphaark=args.alphaark,
            complete=args.complete,
            full_experience=desktop,
            local_node=args.local_node,
            on_demand=args.on_demand,
        )
        _stage_portable_python(stage_root, include_pyside6=desktop)
        _sanitize_staged_files(stage_root, keep_coop=bool(args.complete or desktop))
        _write_launchers_and_docs(stage_root)
        if args.node_release:
            if __package__:
                from .release_node import stage_node
            else:
                from release_node import stage_node
            stage_node(repo_root, stage_root, args.node_release.resolve())
        if desktop:
            _customize_full_experience(stage_root, on_demand=args.on_demand)
        elif args.complete:
            _customize_complete(stage_root)
        elif args.alphaark:
            _customize_alphaark(stage_root)
        _stage_licenses_and_sources(repo_root, stage_root)
        file_count, digest = _pack_zip_and_sha256(staging_parent, out_zip, package)
        if not args.skip_audit:
            audit_release_zip(out_zip, package, allow_desktop=desktop)
        size_mb = out_zip.stat().st_size / (1024 * 1024)
        print(
            f"\n[构建完成] {out_zip}\n"
            f"  文件数：{file_count}\n"
            f"  体积：{size_mb:.2f} MB\n"
            f"  SHA-256：{digest}",
            flush=True,
        )
        return 0
    finally:
        if not args.keep_staging:
            shutil.rmtree(staging_parent, ignore_errors=True)
        else:
            print(f"[保留 staging] {staging_parent}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
