"""针对 build_portable_release.py 中 full_experience 静态协议表白名单打包的离线隔离测试。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Mapping

import pytest


MAA_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = MAA_ROOT / "scripts" / "build_portable_release.py"
REAL_PROTO_DIR = MAA_ROOT / "data" / "stronghold_proto"
REAL_LICENSES_DIR = MAA_ROOT / "models" / "alphaark" / "licenses"

EXPECTED_PROTO_FILES: tuple[str, ...] = (
    "char-names.zh_CN.json",
    "chess-id-map.zh_CN.json",
    "covenants.zh_CN.json",
    "enemy-effects.json",
    "enemy-names.zh_CN.json",
    "item-effects.json",
    "skill-info.zh_CN.json",
)

ALPHAARK_LICENSE_REL_PATHS: tuple[str, ...] = (
    "MaaFramework-5.16.1-source.zip",
    "MaaTouch-1.1.0-source.zip",
    "StrongholdAssistant/NOTICE",
    "StrongholdAssistant/LICENSE",
    "StrongholdAssistant/LICENSE.upstream",
)

EXTRA_ONNX_MODELS: tuple[str, ...] = (
    "solo20_junge_tiny3.onnx",
    "solo20_junge_tiny3.facing.npz",
    "solo20_tiny3_recruit.onnx",
    "solo20_tiny3_recruit.facing.npz",
    "solo20_tiny3_recruit.item.npz",
    "solo20_tiny3_facing.onnx",
    "solo20_tiny3_facing.facing.npz",
)


def _load_build_portable_release():
    spec = importlib.util.spec_from_file_location("build_portable_release", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bpr = _load_build_portable_release()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture(scope="module")
def cached_alphaark_licenses(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cache_dir = tmp_path_factory.mktemp("alphaark_licenses_cache")
    for rel in ALPHAARK_LICENSE_REL_PATHS:
        real_file = REAL_LICENSES_DIR / rel
        assert real_file.is_file(), f"缺少 AlphaArk 许可证基准文件：{real_file}"
        _link_or_copy(real_file, cache_dir / rel)
    return cache_dir


def _build_minimal_repo(
    repo_root: Path,
    licenses_cache: Path,
    proto_files: Mapping[str, bytes] | None,
) -> Path:
    """在临时目录构造满足 _stage_project_files 真实执行的最小隔离仓库（零 monkeypatch）。"""
    maa_src = repo_root / "stronghold_maa"

    for fname in bpr.MAA_ROOT_FILES:
        _write_bytes(maa_src / fname, b"# stub\n")
    _write_bytes(maa_src / "desktop_app.py", b"# desktop stub\n")
    _write_bytes(maa_src / "overlay_window.py", b"# overlay stub\n")
    _write_bytes(maa_src / "bin" / "stronghold_cap.exe", b"MZ-cap-stub")
    _write_bytes(maa_src / "native" / "stronghold_cap" / "ak-cap.c", b"/* stub */\n")

    _write_bytes(maa_src / "agent" / "__init__.py", b"# agent stub\n")
    _write_bytes(maa_src / "ui" / "index.html", b"<!doctype html><html><body></body></html>\n")
    _write_bytes(maa_src / "config" / "maa_option.json", b"{}\n")
    _write_bytes(maa_src / "resource" / "base" / "image" / "stronghold_flow" / "stub.png", b"\x89PNG\r\n\x1a\n")
    _write_bytes(maa_src / "resource" / "base" / "pipeline" / "stronghold.json", b"{}\n")
    for ocr_name in ("det.onnx", "rec.onnx", "keys.txt"):
        _write_bytes(maa_src / "resource" / "base" / "model" / "ocr" / ocr_name, b"ocr-stub")
    _write_bytes(maa_src / "resource" / "data" / "strategy_portraits_v2.npz", b"PK\x03\x04")
    _write_bytes(maa_src / "data" / "operator_avatars" / "stub.png", b"\x89PNG\r\n\x1a\n")

    if proto_files is not None:
        proto_dir = maa_src / "data" / "stronghold_proto"
        proto_dir.mkdir(parents=True, exist_ok=True)
        for rel_name, payload in proto_files.items():
            _write_bytes(proto_dir / rel_name, payload)

    aa_src = maa_src / "models" / "alphaark"
    aa_weight = b"alphaark-weight-stub"
    _write_bytes(aa_src / "weights.bin", aa_weight)
    _write_bytes(
        aa_src / "manifest.json",
        json.dumps({"sha256": {"weights.bin": hashlib.sha256(aa_weight).hexdigest()}}).encode("utf-8"),
    )
    _write_bytes(aa_src / "AlphaArk-source.zip", b"PK\x05\x06" + (b"\x00" * 18))
    for rel in ALPHAARK_LICENSE_REL_PATHS:
        _link_or_copy(licenses_cache / rel, aa_src / "licenses" / rel)
    _write_bytes(maa_src / "alphaark" / "README.md", b"# AlphaArk\n")
    _write_bytes(maa_src / "alphaark" / "selfcheck.py", b"print('ok')\n")

    bw_src = maa_src / "models" / "alphaark_bloodwolf"
    bw_weight = b"bloodwolf-weight-stub"
    _write_bytes(bw_src / "weights.bin", bw_weight)
    _write_bytes(
        bw_src / "manifest.json",
        json.dumps(
            {
                "variant": "bloodwolf",
                "sha256": {"weights.bin": hashlib.sha256(bw_weight).hexdigest()},
            }
        ).encode("utf-8"),
    )

    for extra_model in EXTRA_ONNX_MODELS:
        _write_bytes(maa_src / "models" / extra_model, b"onnx-stub")

    rl_src = repo_root / "stronghold_rl_ai"
    for fname in bpr.RL_RUNTIME_FILES:
        _write_bytes(rl_src / fname, b"# rl stub\n")
    _write_bytes(rl_src / "data" / "stub.json", b"{}\n")

    nana_src = repo_root / "nana_placement"
    for fname in bpr.NANA_RUNTIME_FILES:
        _write_bytes(nana_src / fname, b"# nana stub\n")

    _write_bytes(repo_root / "live_log_visualizer" / "server.py", b"# viz stub\n")
    return repo_root


def _synthetic_proto_payloads() -> dict[str, bytes]:
    return {
        "char-names.zh_CN.json": '{"char_103_angel": "能天使"}\n'.encode("utf-8"),
        "chess-id-map.zh_CN.json": '{"chess_1": "char_103_angel"}\r\n'.encode("utf-8"),
        "covenants.zh_CN.json": '{\n  "bond_1": {"name": "远见"}\n}\n'.encode("utf-8"),
        "enemy-effects.json": '{"aceffect_enemy_47": {"atk": 1.1, "hp": 1.2}}\n'.encode("utf-8"),
        "enemy-names.zh_CN.json": '{"enemy_1001": "源石虫"}\n'.encode("utf-8"),
        "item-effects.json": '{"item_01": {"desc": "战术装备"}}\r\n'.encode("utf-8"),
        "skill-info.zh_CN.json": '{"skchr_angel_3": {"name": "过载模式"}}\n'.encode("utf-8"),
    }


@pytest.mark.parametrize("asset", ("workbench.js", "workbench.css"))
def test_packaging_rejects_missing_workbench_assets(
    tmp_path: Path, cached_alphaark_licenses: Path, asset: str,
) -> None:
    repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, _synthetic_proto_payloads())
    ui = repo / "stronghold_maa" / "ui"
    (ui / "index.html").write_text(
        '<link href="/ui/workbench.css" rel="stylesheet"><script src="/ui/workbench.js"></script>',
        encoding="utf-8",
    )
    for filename in ("workbench.js", "workbench.css"):
        if filename != asset:
            (ui / filename).write_bytes(b"/* built */")
    with pytest.raises(FileNotFoundError, match=asset):
        bpr._stage_project_files(repo, tmp_path / "stage", full_experience=True)


@pytest.mark.parametrize("with_local_models", [False, True])
def test_on_demand_desktop_does_not_require_or_copy_decision_models(tmp_path, with_local_models):
    licenses = tmp_path / "licenses"
    for name in ALPHAARK_LICENSE_REL_PATHS:
        _write_bytes(licenses / name, b"fixture")
    repo = _build_minimal_repo(tmp_path / "repo", licenses, _synthetic_proto_payloads())
    maa = repo / "stronghold_maa"
    if not with_local_models:
        (maa / "models").rename(maa / "unused")
    _write_bytes(maa / "model_library" / "models.sqlite3", b"private")
    _write_bytes(maa / "model_library" / "objects" / "trial", b"private")
    stage = tmp_path / "stage" / bpr.ON_DEMAND_DIR
    bpr._stage_project_files(repo, stage, full_experience=True, on_demand=True)
    app = stage / "stronghold_maa"
    assert (app / "desktop_app.py").is_file() and (app / "model_library.py").is_file()
    assert (app / "models.on-demand").is_file()
    assert (app / "resource/base/model/ocr/det.onnx").is_file()
    assert not (app / "models").exists() and not (app / "model_library").exists()
    assert not (app / "alphaark.only").exists()


@pytest.mark.parametrize("name", [
    "stronghold_maa/models/demo.onnx", "stronghold_maa/model_library/objects/private",
    "stronghold_maa/model_library/models.sqlite3", "stronghold_maa/ui/mine.shmodel",
])
def test_on_demand_audit_blocks_personal_models_and_indexes(tmp_path, name):
    stage = tmp_path / "stage"
    _write_bytes(stage / bpr.ON_DEMAND_DIR / name, b"private")
    output = tmp_path / "out" / bpr.ON_DEMAND_ZIP
    bpr._pack_zip_and_sha256(stage, output, package=bpr.ON_DEMAND_DIR)
    with pytest.raises(SystemExit):
        bpr.audit_release_zip(output, package=bpr.ON_DEMAND_DIR, allow_desktop=True)


def test_proto_runtime_whitelist_matches_exact_seven_tables() -> None:
    assert tuple(bpr.STRONGHOLD_PROTO_RUNTIME_FILES) == EXPECTED_PROTO_FILES
    assert len(set(bpr.STRONGHOLD_PROTO_RUNTIME_FILES)) == 7
    for entry in bpr.STRONGHOLD_PROTO_RUNTIME_FILES:
        assert isinstance(entry, str) and entry == entry.strip() and entry
        assert "/" not in entry and "\\" not in entry
        entry_path = Path(entry)
        assert not entry_path.is_absolute() and not entry_path.drive
        assert entry_path.name == entry and entry_path.parent == Path(".") and len(entry_path.parts) == 1
        assert entry_path.suffix == ".json" and len(entry_path.stem) > 0


def test_full_experience_stages_only_whitelisted_tables_and_ignores_extra_files(
    tmp_path: Path,
    cached_alphaark_licenses: Path,
) -> None:
    expected_tables = _synthetic_proto_payloads()
    polluted_inputs = dict(expected_tables)
    polluted_inputs.update(
        {
            "extra-unlisted.json": b'{"unexpected": true}\n',
            "flow_context_cache.json": b'{"schemaVersion": 2}\n',
            "live_capture_active.json": b'{"pid": 1234}\n',
            "capture_trace.log": b"2026-12-23 packet log\n",
            "sample_dump.pcapng": b"\x0a\x0d\x0d\x0a",
            "char-names.zh_CN.json.bak": b"{}",
            "README.md": b"# internal notes\n",
            "nested/enemy-effects.json": b"{}",
            "__pycache__/cache.pyc": b"\x00\x01",
        }
    )

    fake_repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, polluted_inputs)
    stage_root = tmp_path / "stage" / bpr.FULL_EXPERIENCE_DIR

    bpr._stage_project_files(fake_repo, stage_root, full_experience=True)

    staged_models = stage_root / "stronghold_maa" / "models"
    assert not any((staged_models / name).exists() for name in EXTRA_ONNX_MODELS)
    staged_proto_dir = stage_root / "stronghold_maa" / "data" / "stronghold_proto"
    assert staged_proto_dir.is_dir()

    staged_entries = [
        p.relative_to(staged_proto_dir).as_posix()
        for p in sorted(staged_proto_dir.rglob("*"))
    ]
    assert staged_entries == sorted(EXPECTED_PROTO_FILES)

    for name, expected_raw in expected_tables.items():
        staged_file = staged_proto_dir / name
        assert staged_file.is_file()
        assert staged_file.read_bytes() == expected_raw


def test_full_experience_real_proto_tables_are_byte_identical_and_pass_audit(
    tmp_path: Path,
    cached_alphaark_licenses: Path,
) -> None:
    real_tables: dict[str, bytes] = {}
    for name in EXPECTED_PROTO_FILES:
        src_path = REAL_PROTO_DIR / name
        assert src_path.is_file(), f"真实仓库缺少运行期静态表：{src_path}"
        raw = src_path.read_bytes()
        assert len(raw) > 2, f"真实运行期静态表为空：{src_path}"
        real_tables[name] = raw

    repo_inputs = dict(real_tables)
    repo_inputs["unexpected_runtime.log"] = b"should never be packaged\n"
    repo_inputs["unexpected_extra.json"] = b'{"leak": true}\n'

    fake_repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, repo_inputs)
    stage_root = tmp_path / "stage_full" / bpr.FULL_EXPERIENCE_DIR
    bpr._stage_project_files(fake_repo, stage_root, full_experience=True)

    staged_proto_dir = stage_root / "stronghold_maa" / "data" / "stronghold_proto"
    staged_names = [p.relative_to(staged_proto_dir).as_posix() for p in sorted(staged_proto_dir.rglob("*"))]
    assert staged_names == sorted(EXPECTED_PROTO_FILES)

    for name, expected_raw in real_tables.items():
        actual_raw = (staged_proto_dir / name).read_bytes()
        assert actual_raw == expected_raw
        assert hashlib.sha256(actual_raw).hexdigest() == hashlib.sha256(expected_raw).hexdigest()

    # 验证打入 ZIP 后保留原隐私审计且 7 张表在压缩包内仍按字节一致
    audit_parent = tmp_path / "audit_pack"
    audit_pkg_dir = audit_parent / bpr.FULL_EXPERIENCE_DIR
    _write_bytes(audit_pkg_dir / "stronghold_maa" / "desktop_app.py", b"# desktop entry\n")
    for name in EXPECTED_PROTO_FILES:
        bpr._copy_file(
            staged_proto_dir / name,
            audit_pkg_dir / "stronghold_maa" / "data" / "stronghold_proto" / name,
        )

    out_zip = tmp_path / "out" / bpr.FULL_EXPERIENCE_ZIP
    bpr._pack_zip_and_sha256(audit_parent, out_zip, package=bpr.FULL_EXPERIENCE_DIR)
    audit_stats = bpr.audit_release_zip(out_zip, package=bpr.FULL_EXPERIENCE_DIR, allow_desktop=True)
    assert audit_stats["scanned_text"] == len(EXPECTED_PROTO_FILES) + 1

    with zipfile.ZipFile(out_zip, mode="r") as zf:
        for name, expected_raw in real_tables.items():
            arcname = f"{bpr.FULL_EXPERIENCE_DIR}/stronghold_maa/data/stronghold_proto/{name}"
            assert zf.read(arcname) == expected_raw

    # 验证原审计未放宽：一旦某张表被注入本地绝对路径敏感词，audit_release_zip 必须失败
    tampered_parent = tmp_path / "tampered_pack"
    tampered_proto = (
        tampered_parent
        / bpr.FULL_EXPERIENCE_DIR
        / "stronghold_maa"
        / "data"
        / "stronghold_proto"
        / "enemy-effects.json"
    )
    _write_bytes(tampered_proto, b'{"leaked_path": "E:/local_private_dir/dump.json"}\n')
    tampered_zip = tmp_path / "out_tampered" / bpr.FULL_EXPERIENCE_ZIP
    bpr._pack_zip_and_sha256(tampered_parent, tampered_zip, package=bpr.FULL_EXPERIENCE_DIR)
    with pytest.raises(SystemExit) as exc_info:
        bpr.audit_release_zip(tampered_zip, package=bpr.FULL_EXPERIENCE_DIR, allow_desktop=True)
    assert exc_info.value.code == 2


@pytest.mark.parametrize("missing_name", EXPECTED_PROTO_FILES)
def test_full_experience_missing_any_proto_table_fails_explicitly(
    tmp_path: Path,
    cached_alphaark_licenses: Path,
    missing_name: str,
) -> None:
    incomplete_tables = _synthetic_proto_payloads()
    del incomplete_tables[missing_name]
    incomplete_tables["distractor_other.json"] = b"{}\n"

    fake_repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, incomplete_tables)
    stage_root = tmp_path / "stage" / bpr.FULL_EXPERIENCE_DIR

    with pytest.raises(FileNotFoundError) as exc_info:
        bpr._stage_project_files(fake_repo, stage_root, full_experience=True)
    assert missing_name in str(exc_info.value)


def test_full_experience_missing_entire_proto_dir_fails_explicitly(
    tmp_path: Path,
    cached_alphaark_licenses: Path,
) -> None:
    fake_repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, proto_files=None)
    stage_root = tmp_path / "stage" / bpr.FULL_EXPERIENCE_DIR

    with pytest.raises(FileNotFoundError) as exc_info:
        bpr._stage_project_files(fake_repo, stage_root, full_experience=True)
    assert EXPECTED_PROTO_FILES[0] in str(exc_info.value)


def test_non_full_experience_branches_do_not_stage_proto_tables(
    tmp_path: Path,
    cached_alphaark_licenses: Path,
) -> None:
    tables_with_extras = _synthetic_proto_payloads()
    tables_with_extras["capture.log"] = b"log\n"
    fake_repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, tables_with_extras)

    for label, kwargs in (
        ("solo", {"alphaark": False, "complete": False, "full_experience": False}),
        ("complete", {"alphaark": False, "complete": True, "full_experience": False}),
        ("alphaark", {"alphaark": True, "complete": False, "full_experience": False}),
    ):
        stage_root = tmp_path / f"stage_{label}"
        bpr._stage_project_files(fake_repo, stage_root, **kwargs)
        app = stage_root / "stronghold_maa"
        assert not (app / "data" / "stronghold_proto").exists()
        assert not any((app / "models" / name).exists() for name in EXTRA_ONNX_MODELS)
        assert (app / "models.on-demand").exists() == (label == "solo")


def test_stage_portable_python_and_pack_exclude_case_insensitive_log_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    fake_py = tmp_path / "fake_py_base"
    for fname in bpr.PYTHON_ROOT_FILES:
        _write_bytes(fake_py / fname, b"stub")
    _write_bytes(fake_py / "DLLs" / "_sqlite3.pyd", b"pyd")
    _write_bytes(fake_py / "DLLs" / "driver.Log", b"dll log")
    _write_bytes(fake_py / "Lib" / "os.py", b"# os\n")
    _write_bytes(fake_py / "Lib" / "logging" / "__init__.py", b"# stdlib logging\n")
    _write_bytes(fake_py / "Lib" / "trace.LOG", b"lib log")

    sp = fake_py / "Lib" / "site-packages"
    _write_bytes(sp / "PySide6" / "__init__.py", b"# pyside6\n")
    _write_bytes(sp / "PySide6" / "helper_logic.py", b"# valid .py\n")
    _write_bytes(sp / "PySide6" / "debug.log", b"[1223/000000.000:WARNING] chromium warning\n")
    _write_bytes(sp / "PySide6" / "QtWebEngine.LOG", b"uppercase log\n")
    _write_bytes(sp / "top_stray.log", b"top file log\n")

    monkeypatch.setattr(bpr.sys, "base_prefix", str(fake_py))
    monkeypatch.setattr(
        bpr.md,
        "distribution",
        lambda _name: SimpleNamespace(files=["PySide6/__init__.py", "top_stray.log"]),
    )

    stage_parent = tmp_path / "stage_parent"
    stage_root = stage_parent / bpr.FULL_EXPERIENCE_DIR
    bpr._stage_portable_python(stage_root, include_pyside6=True)

    py_staged = stage_root / "runtime" / "python"
    assert (py_staged / "Lib" / "logging" / "__init__.py").is_file()
    assert (py_staged / "Lib" / "site-packages" / "PySide6" / "__init__.py").is_file()
    assert (py_staged / "Lib" / "site-packages" / "PySide6" / "helper_logic.py").is_file()
    assert not [p for p in stage_root.rglob("*") if p.is_file() and p.name.lower().endswith(".log")]

    # 即使压缩前目录中意外残留混合大小写 .log，_pack_zip_and_sha256 也必须排除且合法文件通过审计
    _write_bytes(py_staged / "Lib" / "site-packages" / "PySide6" / "debug.log", b"late log\n")
    _write_bytes(stage_root / "stronghold_maa" / "ui" / "Console.Log", b"ui log\n")
    _write_bytes(stage_root / "stronghold_maa" / "ui" / "console.log.js", b"export const ok = 1;\n")
    out_zip = tmp_path / "out" / bpr.FULL_EXPERIENCE_ZIP
    bpr._pack_zip_and_sha256(stage_parent, out_zip, package=bpr.FULL_EXPERIENCE_DIR)

    with zipfile.ZipFile(out_zip, mode="r") as zf:
        names = zf.namelist()
    assert not [n for n in names if n.lower().endswith(".log")]
    assert f"{bpr.FULL_EXPERIENCE_DIR}/stronghold_maa/ui/console.log.js" in names
    bpr.audit_release_zip(out_zip, package=bpr.FULL_EXPERIENCE_DIR, allow_desktop=True)


@pytest.mark.parametrize(
    "bad_rel_path",
    (
        "runtime/python/Lib/site-packages/PySide6/debug.log",
        "runtime/python/Lib/site-packages/PySide6/DEBUG.LOG",
        "stronghold_maa/MixedCase.Log",
    ),
)
def test_audit_release_zip_rejects_any_case_insensitive_log_entry(
    tmp_path: Path,
    bad_rel_path: str,
) -> None:
    micro_zip = tmp_path / "micro_bad.zip"
    pkg = bpr.FULL_EXPERIENCE_DIR
    with zipfile.ZipFile(micro_zip, mode="w") as zf:
        zf.comment = b""
        zi_ok = zipfile.ZipInfo(f"{pkg}/stronghold_maa/ui/console.log.js", date_time=bpr.NEUTRAL_ZIP_TIME)
        zf.writestr(zi_ok, b"const x = 1;\n")
        zi_bad = zipfile.ZipInfo(f"{pkg}/{bad_rel_path}", date_time=bpr.NEUTRAL_ZIP_TIME)
        zf.writestr(zi_bad, b"warning line\n")

    with pytest.raises(SystemExit) as exc_info:
        bpr.audit_release_zip(micro_zip, package=pkg, allow_desktop=True)
    assert exc_info.value.code == 2


def test_local_node_is_opt_in_and_excludes_recordings(tmp_path: Path, cached_alphaark_licenses: Path) -> None:
    repo = _build_minimal_repo(tmp_path / "repo", cached_alphaark_licenses, _synthetic_proto_payloads())
    sidecar = repo / "stronghold_maa" / "packet_sidecar"
    for name in (*bpr._LOCAL_NODE_FILES, "node_modules/pkg/test.js", "data/record.json", "private.pcapng"):
        _write_bytes(sidecar / name, b"fixture")
    normal = tmp_path / "normal"
    bpr._stage_project_files(repo, normal, full_experience=True)
    assert not (normal / "stronghold_maa" / "packet_sidecar").exists()

    local = tmp_path / "local"
    bpr._stage_project_files(repo, local, full_experience=True, local_node=True)
    dst = local / "stronghold_maa" / "packet_sidecar"
    assert {p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()} == set(bpr._LOCAL_NODE_FILES)
    assert "本地验证" in (dst / "README.md").read_text(encoding="utf-8")
    assert "本地验证" not in (sidecar / "README.md").read_text(encoding="utf-8")


def test_local_node_fails_closed_before_staging_partial_assets(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    for name in bpr._LOCAL_NODE_FILES:
        if name != "data/versions.json":
            _write_bytes(src / "packet_sidecar" / name, b"fixture")
    with pytest.raises(FileNotFoundError, match="versions.json"):
        bpr._stage_local_node(src, dst)
    assert not dst.exists()


def test_portable_licenses_and_editable_frontend(tmp_path: Path) -> None:
    repo = MAA_ROOT.parent
    stage = tmp_path / "stage" / bpr.PACKAGE_DIR_NAME
    guide = stage / "使用说明.md"
    _write_bytes(guide, b"# Portable\n")
    nested = stage / "stronghold_maa" / "models" / "alphaark" / "LICENSE"
    _write_bytes(nested, b"upstream license\n")
    bpr._stage_licenses_and_sources(repo, stage)
    assert nested.read_bytes() == b"upstream license\n"
    assert guide.read_text(encoding="utf-8").startswith("# Portable\n")
    assert "AGPL-3.0-only" in guide.read_text(encoding="utf-8")
    assert "CC BY-NC 4.0" in (stage / "NOTICE.md").read_text(encoding="utf-8")

    assets = {f.relative_to(MAA_ROOT / "frontend").as_posix()
              for f in (MAA_ROOT / "frontend/src").rglob("*")
              if f.is_file() and f.suffix in {".ts", ".vue", ".css"}}
    assert assets and assets <= set(bpr._FRONTEND_SOURCE)
    out = tmp_path / "portable.zip"
    bpr._pack_zip_and_sha256(stage.parent, out)
    bpr.audit_release_zip(out)
    with zipfile.ZipFile(out) as zf:
        prefix = bpr.PACKAGE_DIR_NAME + "/"
        for name in ("LICENSE", "NOTICE.md", "LICENSES/GPL-3.0.txt"):
            assert zf.read(prefix + name) == (repo / name).read_bytes()
        assert b"GNU AFFERO GENERAL PUBLIC LICENSE" in zf.read(prefix + "LICENSE")
        assert b"GNU GENERAL PUBLIC LICENSE" in zf.read(prefix + "LICENSES/GPL-3.0.txt")
        for name in bpr._FRONTEND_SOURCE:
            rel = "stronghold_maa/frontend/" + name
            assert zf.read(prefix + rel) == (repo / rel).read_bytes()
        assert not any("node_modules/" in name for name in zf.namelist())


def test_missing_project_license_stops_packaging(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        bpr._stage_licenses_and_sources(tmp_path / "empty", tmp_path / "stage")


@pytest.mark.parametrize("name", ["LICENSE", "frontend/src/store.ts", "frontend/src/Icon.vue"])
def test_source_and_license_privacy_audit(tmp_path: Path, name: str) -> None:
    out = tmp_path / "invalid.zip"
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(f"{bpr.PACKAGE_DIR_NAME}/{name}", b"model_source.local")
    with pytest.raises(SystemExit) as exc:
        bpr.audit_release_zip(out)
    assert exc.value.code == 2
