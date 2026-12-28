# SPDX-License-Identifier: GPL-3.0-or-later
"""三套社区原生模型注册、双源拼装激活、原子回滚与玩法隔离测试。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest import mock
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import model_catalog as catalog
from agent import model_community as mc
from agent.model_catalog import ModelError, digest
from agent.model_library import ModelLibrary
from web_ui import StrongholdWebController


def _env_dir(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


RUNNERS_DIST_DIR = _env_dir("STRONGHOLD_COMMUNITY_RUNNERS_DIST")
COMMUNITY_CACHE_ROOT = _env_dir("STRONGHOLD_COMMUNITY_MODELS_DIR")
SOURCE_ALPHAARK_ROOT = _env_dir("STRONGHOLD_BASE_ALPHAARK_DIR")

_SKIP_REAL_ASSETS = pytest.mark.skipif(
    not (RUNNERS_DIST_DIR and COMMUNITY_CACHE_ROOT and SOURCE_ALPHAARK_ROOT),
    reason=(
        "未设置有效环境变量 STRONGHOLD_COMMUNITY_RUNNERS_DIST / "
        "STRONGHOLD_COMMUNITY_MODELS_DIR / STRONGHOLD_BASE_ALPHAARK_DIR，"
        "跳过依赖本机真实运行器与权重的集成测试"
    ),
)

EXPECTED_COND_EXE_SHA = "9b1c44e1e9b39f54bf45951b4092ed845dfff58ae259cc17c9e5c4570fa7ab22"
EXPECTED_SIRACUSA_EXE_SHA = "3e4db7955f705fb22cdbede82869b951e1ed172aa84430db046db75f8b328bf5"

PACK_FILES: dict[str, tuple[str, list[str], str]] = {
    "archettto_alphaark_v032": (
        "v0.3.2",
        ["econ-v0.3.2", "econ-v0.3.2.json", "placement-v0.2.0.genrs"],
        "Archettto/alpha-ark",
    ),
    "jiyideshenke_alphaark_cond_v031": (
        "econ-v0.3.1-cond",
        ["cur", "cur.json", "MODEL_CARD.md", "placement-v0.2.0.genrs"],
        "jiyideshenke/alpha-ark-cond",
    ),
    "jayzili_siracusa_v23": (
        "main",
        ["siracusa-v23.bin", "siracusa-v23.json", "placement/gen3.genrs"],
        "JayziLi/siracusa-ai",
    ),
    "jayzili_victoria_v1": (
        "main",
        ["victoria-v1.bin", "victoria-v1.json", "placement/vic1.genrs"],
        "JayziLi/siracusa-ai",
    ),
}

SIRACUSA_ZIP_ENTRIES = (
    "alphaark_cpu.exe",
    "data/gain.json",
    "runner_data/tables.json",
    "runner_data/loadout.json",
    "runner_data/diy.json",
    "runner_data/victoria/diy.json",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_community_manifest_bytes() -> bytes:
    packs = []
    for pack_id, (tag, rels, repo) in PACK_FILES.items():
        if pack_id == "archettto_alphaark_v032":
            mode = "alphaark_native_compat"
        elif pack_id == "jiyideshenke_alphaark_cond_v031":
            mode = "alphaark_cond_runtime"
        else:
            mode = "alphaark_custom_rust_runtime"
        files = []
        for rel in rels:
            fp = COMMUNITY_CACHE_ROOT / pack_id / rel
            files.append({
                "local_relpath": rel,
                "size_bytes": fp.stat().st_size,
                "sha256": _sha256_file(fp),
                "url": f"https://github.com/{repo}/releases/download/{tag}/{Path(rel).name}",
            })
        packs.append({
            "pack_id": pack_id,
            "name": f"社区模型 {pack_id}",
            "source_repo": repo,
            "release_tag": tag,
            "integration_mode": mode,
            "auto_download_default": True,
            "code_license": "GPL-3.0-or-later",
            "weights_license": "CC BY-NC 4.0",
            "runtime_notes": "社区原生模型测试包",
            "files": files,
        })
    return json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T10:00:00Z",
        "pack_count": len(packs),
        "packs": packs,
    }, ensure_ascii=False).encode("utf-8")


def _build_mock_official_release(out_dir: Path) -> tuple[Path, dict[str, Path]]:
    """基于本机只读 2.8.01 models/alphaark/ 构造模拟正式目录与共享组件 zip。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_meta = json.loads((SOURCE_ALPHAARK_ROOT / "manifest.json").read_bytes())
    all_hashes: dict[str, str] = dict(alpha_meta["sha256"])
    all_hashes.pop("SHA256SUMS", None)
    alpha_meta["sha256"] = dict(all_hashes)
    # 使用真实 alphaark_cpu.exe 对应的白名单哈希，避免触发 check_model 拦截。
    # 注：本测试只验证双源拼装与运行器哈希校验；对于 archettto_alphaark_v032 另行用真实目录哈希。
    alpha_exe_sha = _sha256_file(SOURCE_ALPHAARK_ROOT / "alphaark_cpu.exe")

    shared_data_rels = sorted(
        rel for rel in all_hashes
        if rel.startswith("data/") or rel.startswith("training/")
        or rel in ("tables_v3_1_1.json", "diy_v3_1_1.json", "LICENSE", "NOTICE.md")
    )
    shared_place_rels = ["placement-v0.2.0.genrs", "placement-scorer-v0.1.0.bin"]
    runtime_rels = sorted(
        rel for rel in all_hashes
        if rel not in set(shared_data_rels)
        and rel not in set(shared_place_rels)
        and rel not in ("manifest.json", "SHA256SUMS")
    )

    seen_shas: set[str] = set()
    files_map: dict[str, str] = {}

    def _pack_part(zip_name: str, rels: list[str]) -> tuple[dict, Path]:
        zpath = out_dir / zip_name
        entries: dict[str, list] = {}
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
            for rel in rels:
                arc_name = f"alphaark/{rel}"
                fp = SOURCE_ALPHAARK_ROOT / rel
                data = fp.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                files_map[arc_name] = sha
                if sha in seen_shas:
                    continue
                seen_shas.add(sha)
                zf.writestr(arc_name, data)
                entries[arc_name] = [sha, len(data)]
        part = {
            "tag": "mock-v4",
            "sha256": _sha256_file(zpath),
            "size": zpath.stat().st_size,
            "entries": entries,
        }
        return part, zpath

    # 生成与本机实际 exe 匹配且写入 mock alphaark/manifest.json 的清单
    shared_data_part, shared_data_zip = _pack_part("shared-data.zip", shared_data_rels)
    shared_place_part, shared_place_zip = _pack_part("shared-placement.zip", shared_place_rels)
    manifest_bytes = json.dumps(alpha_meta, ensure_ascii=False, indent=2).encode("utf-8")
    runtime_zpath = out_dir / "runtime-alphaark.zip"
    rt_entries: dict[str, list] = {}
    with zipfile.ZipFile(runtime_zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for rel in runtime_rels:
            arc_name = f"alphaark/{rel}"
            data = (SOURCE_ALPHAARK_ROOT / rel).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            files_map[arc_name] = sha
            if sha in seen_shas:
                continue
            seen_shas.add(sha)
            zf.writestr(arc_name, data)
            rt_entries[arc_name] = [sha, len(data)]
        man_sha = hashlib.sha256(manifest_bytes).hexdigest()
        zf.writestr("alphaark/manifest.json", manifest_bytes)
        rt_entries["alphaark/manifest.json"] = [man_sha, len(manifest_bytes)]
        files_map["alphaark/manifest.json"] = man_sha

    runtime_part = {
        "tag": "mock-v4",
        "sha256": _sha256_file(runtime_zpath),
        "size": runtime_zpath.stat().st_size,
        "entries": rt_entries,
    }
    doc = {
        "schema": 1,
        "game": "2.8.01",
        "sequence": 100,
        "parts": {
            "shared-data.zip": shared_data_part,
            "shared-placement.zip": shared_place_part,
            "runtime-alphaark.zip": runtime_part,
        },
        "models": {
            "alphaark": {
                "name": "AlphaArk 原版",
                "description": "模拟正式目录共享基座",
                "version": "v0.3.2-mock",
                "adapter": "alphaark",
                "play_mode": "both",
                "files": files_map,
            }
        },
    }
    cat_path = out_dir / "catalog.json"
    cat_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assets = {
        "catalog.json": cat_path,
        "shared-data.zip": shared_data_zip,
        "shared-placement.zip": shared_place_zip,
        "runtime-alphaark.zip": runtime_zpath,
    }
    # 供调用方按需对齐原版 exe 摘要（若本地开发机 exe 为新编译版本）。
    assert alpha_exe_sha
    return cat_path, assets


def _seed_selfcheck_stubs(app_root: Path) -> None:
    """在临时目录放置 selfcheck 所需的最小静态工作台占位文件。"""
    for rel in (
        "ui/index.html",
        "ui/model_library.js",
        "ui/model_library.css",
        "VERSION",
        "ui/program_updates.js",
        "ui/program_updates.css",
        "resource/base/model/ocr/det.onnx",
        "resource/base/model/ocr/rec.onnx",
        "resource/base/model/ocr/keys.txt",
        "resource/base/pipeline/stronghold.json",
    ):
        fp = app_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"ok")


def _seed_community_db(lib: ModelLibrary, raw: bytes) -> None:
    with lib.connect() as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS model_feeds (source TEXT PRIMARY KEY, "
            "checked INTEGER, body BLOB, seen TEXT)"
        )
        db.execute(
            "INSERT OR REPLACE INTO model_feeds VALUES(?,?,?,?)",
            ("community", 1735380000, raw, "{}"),
        )


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@_SKIP_REAL_ASSETS
def test_clean_on_demand_dual_source_assembly_without_base_alphaark(tmp_path, monkeypatch):
    """干净按需版（不含 models/alphaark）完成 4 套原生包零下载权重复用、双源拼装、握手与 selfcheck。"""
    import model_library as cli
    from agent.alphaark_community import COMMUNITY_EXPECTED_STATUS, check_community_native
    from agent.alphaark_runtime import AlphaArkRuntime

    app_root = tmp_path / "app"
    _seed_selfcheck_stubs(app_root)
    release_dir = tmp_path / "mock_release"
    cat_path, assets = _build_mock_official_release(release_dir)
    real_alpha_exe_sha = _sha256_file(SOURCE_ALPHAARK_ROOT / "alphaark_cpu.exe")

    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(RUNNERS_DIST_DIR))
    monkeypatch.setitem(catalog.RUNNERS, "alphaark", real_alpha_exe_sha)

    downloads: list[str] = []

    def _fake_download(url: str, dest: Path, limit: int, report) -> None:
        downloads.append(url)
        name = url.rsplit("/", 1)[-1]
        if name not in assets:
            pytest.fail(f"意外下载了未知资源: {name}")
        shutil.copyfile(assets[name], dest)
        report(dest.stat().st_size)

    monkeypatch.setattr(catalog, "download", _fake_download)
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("权重应零下载本地复用"))

    lib = ModelLibrary(app_root)
    raw = _build_community_manifest_bytes()
    _seed_community_db(lib, raw)
    assert not (lib.models / "alphaark").exists()

    # 1) 依次安装 3 套新社区原生模型（不含 models/alphaark/ 基座）
    expected_versions: dict[str, str] = {}
    for pack_id, profile_id in (
        ("jiyideshenke_alphaark_cond_v031", "alphaark_cond_v031"),
        ("jayzili_siracusa_v23", "siracusa_v23"),
        ("jayzili_victoria_v1", "victoria_v1"),
    ):
        msg = lib.community_install(pack_id)
        assert profile_id in msg or "就绪" in msg or "已安装" in msg
        prof_dir = lib.models / profile_id
        assert (prof_dir / "manifest.json").is_file()
        assert (prof_dir / "runner_profile.json").is_file()
        meta = json.loads((prof_dir / "manifest.json").read_bytes())
        if profile_id in ("siracusa_v23", "victoria_v1"):
            for rel in SIRACUSA_ZIP_ENTRIES:
                assert (prof_dir / rel).is_file(), f"{profile_id} 缺少 {rel}"
                assert rel in meta["sha256"], f"{profile_id} 清单未登记 {rel}"
        with lib.connect() as db:
            active = lib.active(db)[profile_id]
            ver = active["version"]
            assert catalog._VERSION.fullmatch(ver)
            tag = PACK_FILES[pack_id][0]
            first_weight = PACK_FILES[pack_id][1][0]
            first_sha8 = _sha256_file(COMMUNITY_CACHE_ROOT / pack_id / first_weight)[:8]
            assert ver == f"{tag}-{first_sha8}"
            expected_versions[pack_id] = ver
            installs = mc.list_community_installs(db)
            assert installs[pack_id]["body"]["selectable_profile_id"] == profile_id

        # 真实子进程 status 握手确认
        runner = AlphaArkRuntime(
            root=prof_dir,
            checker=lambda force=False, _p=profile_id, _d=prof_dir: check_community_native(
                _p, force=force, root=_d
            ),
            expected_version=COMMUNITY_EXPECTED_STATUS[profile_id],
        )
        try:
            st = runner.request("status")
        finally:
            runner.close()
        for k, v in COMMUNITY_EXPECTED_STATUS[profile_id].items():
            assert st[k] == v

        assert "校验通过" in lib.community_verify(pack_id)

    # 2) 安装兼容包 archettto_alphaark_v032（干净按需版自动补齐 shared-data/runtime-alphaark 并零下载复用权重）
    compat_msg = lib.community_install("archettto_alphaark_v032")
    assert "alphaark" in compat_msg.lower() or "原版" in compat_msg
    assert (lib.models / "alphaark" / "manifest.json").is_file()

    # 检查 inspect_community_packs 全部 4 套为 ready_selectable
    listed = {row["id"]: row for row in lib.community_list()}
    for pack_id, profile_id in (
        ("archettto_alphaark_v032", "alphaark"),
        ("jiyideshenke_alphaark_cond_v031", "alphaark_cond_v031"),
        ("jayzili_siracusa_v23", "siracusa_v23"),
        ("jayzili_victoria_v1", "victoria_v1"),
    ):
        assert listed[pack_id]["status"] == "ready_selectable"
        assert listed[pack_id]["installed"] is True
        assert listed[pack_id]["selectable_profile_id"] == profile_id

    # selfcheck 须全部校验通过，且未触发任何社区权重或社区运行器外网下载
    from agent import alphaark_runtime
    monkeypatch.setattr(alphaark_runtime, "ROOT", lib.models / "alphaark")
    sc_msg = cli.selfcheck(lib)
    assert "已校验 4 个登记模型包" in sc_msg
    assert downloads
    assert all(
        url.endswith(("catalog.json", "shared-data.zip", "shared-placement.zip", "runtime-alphaark.zip"))
        for url in downloads
    ), downloads


@_SKIP_REAL_ASSETS
def test_dual_source_assembly_rollback_on_bad_runner_or_handshake_failure(tmp_path, monkeypatch):
    """坏运行器哈希与真实握手失败必须全量回滚，不得残留目录/暂存区/SQLite 脏记录或改动既有 alphaark。"""
    from agent.alphaark_runtime import AlphaArkError, AlphaArkRuntime

    app_root = tmp_path / "app"
    base_alpha = app_root / "models" / "alphaark"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, base_alpha)
    before_alpha = _snapshot_tree_hashes(base_alpha)

    bad_runners_dir = tmp_path / "bad_runners"
    bad_runners_dir.mkdir()
    bad_cond_zip = bad_runners_dir / "runtime-community-cond.zip"
    with zipfile.ZipFile(bad_cond_zip, "w") as zf:
        zf.writestr("alphaark_cpu.exe", b"tampered-runner-binary")
    shutil.copy2(RUNNERS_DIST_DIR / "runtime-community-siracusa.zip", bad_runners_dir / "runtime-community-siracusa.zip")

    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(bad_runners_dir))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    lib = ModelLibrary(app_root)
    raw = _build_community_manifest_bytes()
    _seed_community_db(lib, raw)

    # 场景 A：坏运行器哈希
    with pytest.raises(ModelError):
        lib.community_install("jiyideshenke_alphaark_cond_v031")
    assert not (lib.models / "alphaark_cond_v031").exists()
    assert not lib.swap.exists()
    with lib.connect() as db:
        assert "alphaark_cond_v031" not in lib.active(db)
        assert lib.versions(db, "alphaark_cond_v031") == {}
        assert "jiyideshenke_alphaark_cond_v031" not in mc.list_community_installs(db)

    # 场景 B：真实握手失败（运行器合法但 status 握手抛出 AlphaArkError）
    with mock.patch.object(AlphaArkRuntime, "request", side_effect=AlphaArkError("模拟握手失败")):
        with pytest.raises((ModelError, AlphaArkError)):
            lib.community_install("jayzili_siracusa_v23")
    assert not (lib.models / "siracusa_v23").exists()
    assert not lib.swap.exists()
    with lib.connect() as db:
        assert "siracusa_v23" not in lib.active(db)
        assert lib.versions(db, "siracusa_v23") == {}
        assert "jayzili_siracusa_v23" not in mc.list_community_installs(db)

    # 既有 models/alphaark/ 全部文件字节完全未变
    assert _snapshot_tree_hashes(base_alpha) == before_alpha


@_SKIP_REAL_ASSETS
def test_solo_community_native_blocked_in_coop_and_alphaark_only(tmp_path, monkeypatch):
    """玩法隔离红线：siracusa_v23 / victoria_v1 仅单人；联机拒绝启动；alphaark.only 全量隐藏拦截。"""
    app_root = tmp_path / "app"
    base_alpha = app_root / "models" / "alphaark"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, base_alpha)

    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(RUNNERS_DIST_DIR))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    lib = ModelLibrary(app_root)
    _seed_community_db(lib, _build_community_manifest_bytes())
    for pack_id in (
        "jiyideshenke_alphaark_cond_v031",
        "jayzili_siracusa_v23",
        "jayzili_victoria_v1",
    ):
        lib.community_install(pack_id)

    ctrl = StrongholdWebController(root_dir=app_root)
    solo_models = {m["id"]: m for m in ctrl.list_available_models()}
    coop_models = {m["id"]: m for m in ctrl.list_coop_models()}

    for mid in ("alphaark_cond_v031", "siracusa_v23", "victoria_v1"):
        assert mid in solo_models, f"单人列表缺少 {mid}"
    assert "alphaark_cond_v031" in coop_models
    assert "siracusa_v23" not in coop_models
    assert "victoria_v1" not in coop_models

    # victoria_v1 文案须包含模拟器评测提醒
    assert "原作者仅完成模拟器评测，实机运行请留意观察" in solo_models["victoria_v1"]["desc"]

    # 联机启动拒绝 siracusa_v23 / victoria_v1，且不启动子进程
    for solo_id in ("siracusa_v23", "victoria_v1"):
        ok, msg = ctrl.start_task({
            "mode": "dry",
            "brain": "onnx",
            "play_mode": "coop",
            "model_path": solo_id,
        })
        assert not ok
        assert "仅支持单人" in msg
        assert ctrl._proc is None

    # 联机启动放行 alphaark_cond_v031
    import io
    dummy_proc = mock.MagicMock()
    dummy_proc.stdout = io.StringIO("")
    dummy_proc.poll.return_value = 0
    dummy_proc.wait.return_value = 0
    with mock.patch("web_ui.subprocess.Popen", return_value=dummy_proc) as popen_mock:
        ok_cond, msg_cond = ctrl.start_task({
            "mode": "dry",
            "brain": "onnx",
            "play_mode": "coop",
            "model_path": "alphaark_cond_v031",
        })
        assert ok_cond, msg_cond
        popen_mock.assert_called_once()

    # alphaark.only 精简版隐藏全部社区原生模型、拒绝 start_task 启动并拦截安装与校验
    (app_root / "alphaark.only").touch()
    solo_after = {m["id"] for m in ctrl.list_available_models()}
    coop_after = {m["id"] for m in ctrl.list_coop_models()}
    for mid in ("alphaark_cond_v031", "siracusa_v23", "victoria_v1"):
        assert mid not in solo_after
        assert mid not in coop_after
    for blocked_mode in ("solo", "coop"):
        ok_only, msg_only = ctrl.start_task({
            "mode": "dry",
            "brain": "onnx",
            "play_mode": blocked_mode,
            "model_path": "alphaark_cond_v031",
        })
        assert not ok_only
        assert "AlphaArk" in msg_only
        assert ctrl._proc is None
    with pytest.raises(ModelError, match="精简版"):
        lib.community_install("jiyideshenke_alphaark_cond_v031")
    with pytest.raises(ModelError, match="精简版"):
        lib.community_verify("jayzili_siracusa_v23")


def test_catalog_check_model_enforces_solo_mode_and_runner_pin():
    """校验 RUNNERS 硬编码 SHA-256 钉死值、solo 玩法约束与拒绝未钉死 exe / 附加 dll。"""
    assert catalog.RUNNERS["alphaark_cond_v031"] == EXPECTED_COND_EXE_SHA
    assert catalog.RUNNERS["siracusa_v23"] == EXPECTED_SIRACUSA_EXE_SHA
    assert catalog.RUNNERS["victoria_v1"] == EXPECTED_SIRACUSA_EXE_SHA

    def _item(key: str, *, exe_sha: str, play_mode: str, extra: dict[str, str] | None = None) -> dict:
        files = {
            f"{key}/manifest.json": "1" * 64,
            f"{key}/runner_profile.json": "2" * 64,
            f"{key}/alphaark_cpu.exe": exe_sha,
        }
        if extra:
            files.update(extra)
        return {
            "name": f"测试 {key}",
            "version": "main-12345678",
            "adapter": "alphaark",
            "description": "校验测试",
            "play_mode": play_mode,
            "files": files,
        }

    # siracusa_v23 / victoria_v1 拒绝 both，放行 solo
    for solo_key in ("siracusa_v23", "victoria_v1"):
        with pytest.raises(ModelError, match="单人"):
            catalog.check_model(solo_key, _item(solo_key, exe_sha=EXPECTED_SIRACUSA_EXE_SHA, play_mode="both"))
        catalog.check_model(solo_key, _item(solo_key, exe_sha=EXPECTED_SIRACUSA_EXE_SHA, play_mode="solo"))
        with pytest.raises(ModelError, match="引擎"):
            catalog.check_model(solo_key, _item(solo_key, exe_sha="0" * 64, play_mode="solo"))
        with pytest.raises(ModelError, match="不受支持"):
            catalog.check_model(
                solo_key,
                _item(solo_key, exe_sha=EXPECTED_SIRACUSA_EXE_SHA, play_mode="solo", extra={f"{solo_key}/evil.dll": "3" * 64}),
            )

    # alphaark_cond_v031 仅放行 both
    with pytest.raises(ModelError):
        catalog.check_model("alphaark_cond_v031", _item("alphaark_cond_v031", exe_sha=EXPECTED_COND_EXE_SHA, play_mode="solo"))
    catalog.check_model("alphaark_cond_v031", _item("alphaark_cond_v031", exe_sha=EXPECTED_COND_EXE_SHA, play_mode="both"))
    with pytest.raises(ModelError, match="引擎"):
        catalog.check_model("alphaark_cond_v031", _item("alphaark_cond_v031", exe_sha="0" * 64, play_mode="both"))
    with pytest.raises(ModelError, match="不受支持"):
        catalog.check_model(
            "alphaark_cond_v031",
            _item("alphaark_cond_v031", exe_sha=EXPECTED_COND_EXE_SHA, play_mode="both", extra={"alphaark_cond_v031/x.dll": "4" * 64}),
        )


@_SKIP_REAL_ASSETS
def test_online_runner_manifest_download_verify_and_rejections(tmp_path, monkeypatch):
    """覆盖在线运行器清单分支：正常下载验真、压缩包篡改拒绝、恶意 tag 拒绝。"""
    from agent.model_feeds import parse_runners_manifest

    cond_zip = RUNNERS_DIST_DIR / "runtime-community-cond.zip"
    cond_zip_sha = _sha256_file(cond_zip)
    cond_zip_size = cond_zip.stat().st_size

    valid_info = {
        "runner_id": "cond",
        "tag": "community-runners-v1",
        "asset": "runtime-community-cond.zip",
        "sha256": cond_zip_sha,
        "size": cond_zip_size,
        "runner_exe_sha256": EXPECTED_COND_EXE_SHA,
        "source_asset": "AlphaArk-cond-source.zip",
        "source_sha256": "a" * 64,
        "profiles": ["alphaark_cond_v031"],
    }

    # parse_runners_manifest 本身也必须拒绝带路径穿越的恶意 tag。
    bad_manifest_raw = json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T10:00:00Z",
        "runner_count": 1,
        "runners": [{**valid_info, "tag": "v1/../evil"}],
    }).encode("utf-8")
    with pytest.raises(ModelError):
        parse_runners_manifest(bad_manifest_raw)

    monkeypatch.delenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", raising=False)
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("权重应零下载复用"))

    raw_comm = _build_community_manifest_bytes()

    # 场景 1：正常在线拉取并完成拼装握手
    app_ok = tmp_path / "app_ok"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, app_ok / "models" / "alphaark")
    lib_ok = ModelLibrary(app_ok)
    _seed_community_db(lib_ok, raw_comm)
    dl_urls: list[str] = []

    def _dl_ok(url: str, dest: Path, limit: int, report) -> None:
        dl_urls.append(url)
        shutil.copyfile(cond_zip, dest)
        report(dest.stat().st_size)

    monkeypatch.setattr(mc, "fetch_runners_manifest", lambda *_a, **_kw: {"cond": dict(valid_info)})
    monkeypatch.setattr(catalog, "download", _dl_ok)
    msg = lib_ok.community_install("jiyideshenke_alphaark_cond_v031")
    assert "alphaark_cond_v031" in msg
    assert dl_urls == [
        f"https://github.com/{catalog.REPOSITORY}/releases/download/community-runners-v1/runtime-community-cond.zip"
    ]
    assert (lib_ok.models / "alphaark_cond_v031" / "alphaark_cpu.exe").is_file()

    # 场景 2：远端运行器压缩包 SHA-256 篡改拒绝且零残留
    app_bad_sha = tmp_path / "app_bad_sha"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, app_bad_sha / "models" / "alphaark")
    lib_bad_sha = ModelLibrary(app_bad_sha)
    _seed_community_db(lib_bad_sha, raw_comm)

    def _dl_tampered(url: str, dest: Path, limit: int, report) -> None:
        data = bytearray(cond_zip.read_bytes())
        data[-1] ^= 0x01
        dest.write_bytes(bytes(data))
        report(len(data))

    monkeypatch.setattr(catalog, "download", _dl_tampered)
    with pytest.raises(ModelError, match="SHA-256"):
        lib_bad_sha.community_install("jiyideshenke_alphaark_cond_v031")
    assert not (lib_bad_sha.models / "alphaark_cond_v031").exists()
    assert not lib_bad_sha.swap.exists()
    with lib_bad_sha.connect() as db:
        assert "alphaark_cond_v031" not in lib_bad_sha.active(db)
        assert "jiyideshenke_alphaark_cond_v031" not in mc.list_community_installs(db)

    # 场景 3：恶意 tag（含 ../）必须在发起下载前拒绝且零残留
    app_bad_tag = tmp_path / "app_bad_tag"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, app_bad_tag / "models" / "alphaark")
    lib_bad_tag = ModelLibrary(app_bad_tag)
    _seed_community_db(lib_bad_tag, raw_comm)
    monkeypatch.setattr(
        mc,
        "fetch_runners_manifest",
        lambda *_a, **_kw: {"cond": {**valid_info, "tag": "v1/../evil"}},
    )
    monkeypatch.setattr(catalog, "download", lambda *a, **kw: pytest.fail("恶意 tag 不应发起下载"))
    with pytest.raises(ModelError, match="标签"):
        lib_bad_tag.community_install("jiyideshenke_alphaark_cond_v031")
    assert not (lib_bad_tag.models / "alphaark_cond_v031").exists()
    assert not lib_bad_tag.swap.exists()
    with lib_bad_tag.connect() as db:
        assert "alphaark_cond_v031" not in lib_bad_tag.active(db)
        assert "jiyideshenke_alphaark_cond_v031" not in mc.list_community_installs(db)


@_SKIP_REAL_ASSETS
@pytest.mark.parametrize("corrupt_rel", ["data/chess.json", "placement-scorer-v0.1.0.bin"])
def test_corrupted_local_shared_data_rejected_without_network(tmp_path, monkeypatch, corrupt_rel):
    """本地 models/alphaark 共享数据或评分器损坏 1 字节时，禁网下必须拒绝复用并全量回滚。"""
    app_root = tmp_path / "app"
    base_alpha = app_root / "models" / "alphaark"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, base_alpha)
    victim = base_alpha / corrupt_rel
    blob = bytearray(victim.read_bytes())
    blob[0] ^= 0x01
    victim.write_bytes(bytes(blob))
    before_alpha = _snapshot_tree_hashes(base_alpha)

    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(RUNNERS_DIST_DIR))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    def _no_network(*_a, **_kw):
        raise ModelError("离线禁网，无法获取正式目录")

    monkeypatch.setattr(catalog, "download", _no_network)

    lib = ModelLibrary(app_root)
    _seed_community_db(lib, _build_community_manifest_bytes())
    with pytest.raises(ModelError, match="离线禁网"):
        lib.community_install("jiyideshenke_alphaark_cond_v031")
    assert not (lib.models / "alphaark_cond_v031").exists()
    assert not lib.swap.exists()
    with lib.connect() as db:
        assert "alphaark_cond_v031" not in lib.active(db)
        assert lib.versions(db, "alphaark_cond_v031") == {}
        assert "jiyideshenke_alphaark_cond_v031" not in mc.list_community_installs(db)
    assert _snapshot_tree_hashes(base_alpha) == before_alpha


@_SKIP_REAL_ASSETS
def test_activate_after_commit_db_failure_rolls_back_files_and_db(tmp_path, monkeypatch):
    """同一事务钩子 after_commit_db 抛错时，必须原子回滚模型目录、versions、active 与 community_installs。"""
    app_root = tmp_path / "app"
    shutil.copytree(SOURCE_ALPHAARK_ROOT, app_root / "models" / "alphaark")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(COMMUNITY_CACHE_ROOT))
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(RUNNERS_DIST_DIR))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    lib = ModelLibrary(app_root)
    _seed_community_db(lib, _build_community_manifest_bytes())

    def _boom(_tx):
        raise RuntimeError("模拟事务写入失败")

    monkeypatch.setattr(mc, "_upsert_install", lambda *_a, **_kw: _boom(None))
    with pytest.raises(RuntimeError, match="模拟事务写入失败"):
        lib.community_install("jiyideshenke_alphaark_cond_v031")
    assert not (lib.models / "alphaark_cond_v031").exists()
    assert not lib.swap.exists()
    with lib.connect() as db:
        assert "alphaark_cond_v031" not in lib.active(db)
        assert lib.versions(db, "alphaark_cond_v031") == {}
        assert "jiyideshenke_alphaark_cond_v031" not in mc.list_community_installs(db)
        assert db.execute("SELECT COUNT(*) FROM pending").fetchone()[0] == 0


@pytest.mark.parametrize("raw_json", ["[]", "null", "123", '"not-an-object"'])
def test_check_community_native_rejects_non_dict_manifest_json(tmp_path: Path, raw_json: str) -> None:
    """合法但非对象的 manifest.json 必须干净地转为 AlphaArkError，不得泄漏 AttributeError。"""
    from agent.alphaark_community import check_community_native, community_native_status
    from agent.alphaark_runtime import AlphaArkError

    root = tmp_path / "alphaark_cond_v031"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(raw_json, encoding="utf-8")

    with pytest.raises(AlphaArkError, match="清单格式不符"):
        check_community_native("alphaark_cond_v031", root=root)

    st = community_native_status("alphaark_cond_v031", root=root)
    assert st["available"] is False
    assert "清单格式不符" in st["error"]
