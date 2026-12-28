"""Offline tests. No GitHub connection, executable launch or device is needed."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import model_adapters, model_catalog as catalog
from agent.model_catalog import ModelError, digest
from agent.model_library import ModelLibrary
from agent.runtime import debug_dir, file_lock
from scripts.build_model_catalog import build


def _release(root, sequence=1):
    folder = root / f"source{sequence}"
    folder.mkdir()
    paths = {
        "demo.onnx": b"demo model" + bytes([sequence]),
        "demo.facing.npz": b"shared",
        "other.onnx": b"other model",
        "other.facing.npz": b"shared",
    }
    if sequence == 1:
        paths["demo.item.npz"] = b"purchase"
    index = {}
    for name, content in paths.items():
        (folder / name).write_bytes(content)
        index["stronghold_maa/models/" + name] = hashlib.sha256(content).hexdigest()
    (folder / "unpublished.pt").write_bytes(b"private training checkpoint")
    (folder / "inventory.json").write_text(json.dumps(index))
    spec = dict(game="2.8.01", sequence=sequence, source={}, tag="test-release",
                version=str(sequence), models={
                    key: dict(name=key, description="model", adapter="onnx")
                    for key in ("demo", "other")})
    (folder / "release.json").write_text(json.dumps(spec))
    out = root / f"release{sequence}"
    build(folder, folder / "inventory.json", folder / "release.json", out)
    return out


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    library = ModelLibrary(tmp_path / "app")
    release = _release(tmp_path)
    monkeypatch.setattr(catalog, "BOOTSTRAP_SHA256", digest(release / "catalog.json"))
    monkeypatch.setattr(model_adapters, "validate", lambda *args: None)
    monkeypatch.setattr(catalog, "download", lambda *args: pytest.fail("unexpected network access"))
    return library, release


def test_shared_downloads_offline_and_legacy_adoption(sandbox):
    lib, src = sandbox
    assert lib.list()["models"] == [] and not lib.db.exists()
    lib.install("demo", src)
    assert lib.db.exists()
    assert (lib.models / "demo.item.npz").read_bytes() == b"purchase"
    assert not (lib.models / "unpublished.pt").exists()
    assert not (lib.models / "other.onnx").exists()
    assert lib.list()["models"][1]["download_bytes"] == (src / "other.zip").stat().st_size
    (src / "shared-onnx.zip").unlink()
    lib.install("other", src)
    assert len(list(lib.objects.iterdir())) == 4
    assert lib.onnx_entries().keys() == {"demo.onnx", "other.onnx"}
    lib.verify("demo")
    old = lib.models / "other.onnx"
    stamp = old.stat().st_ino
    with lib.connect() as db, db:
        db.execute("DELETE FROM active WHERE id='other'")
    assert "登记" in lib.install("other", src)
    assert old.stat().st_ino == stamp


def test_mismatched_existing_files_are_never_overwritten(sandbox):
    lib, src = sandbox
    lib.models.mkdir(parents=True)
    local = lib.models / "demo.onnx"
    local.write_bytes(b"new training")
    with pytest.raises(ModelError, match="保护"):
        lib.install("demo", src)
    assert local.read_bytes() == b"new training"
    assert lib.onnx_entries() == {}


def test_incomplete_or_bad_download_cannot_be_activated(sandbox):
    lib, src = sandbox
    (src / "demo.zip").write_bytes(b"not a model")
    with pytest.raises(ModelError, match="校验失败"):
        lib.install("demo", src)
    assert not lib.models.exists()
    assert not lib.onnx_entries()


def test_online_updates_keep_old_version_and_rollback_needs_no_network(sandbox, tmp_path, monkeypatch):
    lib, src = sandbox
    lib.install("demo", src)
    second = _release(tmp_path, 2)
    calls = []

    def download(url, path, limit, report):
        calls.append(url)
        shutil.copyfile(second / url.rsplit("/", 1)[-1], path)
        report(path.stat().st_size)

    monkeypatch.setattr(catalog, "download", download)
    lib.sync()
    lib.install("demo")
    assert len(calls) == 2 and calls[1].endswith("/test-release/demo.zip")
    assert not (lib.models / "demo.item.npz").exists()
    with pytest.raises(ModelError, match="回退"):
        lib.sync(src)
    lib.use("demo", "1")
    assert lib.list()["models"][0]["installed"] == "1"
    assert (lib.models / "demo.item.npz").is_file()
    lib.use("demo", "2")
    assert not (lib.models / "demo.item.npz").exists()
    assert len(calls) == 2


@pytest.mark.parametrize("where", ["validate", "rename", "commit"])
def test_failed_activation_preserves_all_original_files(sandbox, tmp_path, monkeypatch, where):
    lib, src = sandbox
    lib.install("demo", src)
    old = {p.name: digest(p) for p in lib.models.iterdir()}
    second = _release(tmp_path, 2)
    monkeypatch.setattr(catalog, "BOOTSTRAP_SHA256", digest(second / "catalog.json"))
    original = Path.rename

    def fail(*args):
        raise OSError("locked file")

    def fail_one_rename(path, target):
        if path == lib.swap / "new" / "demo.facing.npz":
            fail()
        return original(path, target)

    if where == "validate":
        monkeypatch.setattr(model_adapters, "validate", fail)
    elif where == "commit":
        monkeypatch.setattr(lib, "_remember", fail)
    else:
        monkeypatch.setattr(Path, "rename", fail_one_rename)
    with pytest.raises(OSError, match="locked file"):
        lib.install("demo", second)
    assert {p.name: digest(p) for p in lib.models.iterdir()} == old
    assert lib.list()["models"][0]["installed"] == "1"
    assert not lib.swap.exists()


def test_crash_recovery_and_live_lock(sandbox, tmp_path, monkeypatch):
    lib, src = sandbox
    lib.install("demo", src)
    second = _release(tmp_path, 2)
    monkeypatch.setattr(catalog, "BOOTSTRAP_SHA256", digest(second / "catalog.json"))
    with file_lock(debug_dir(lib.root) / "run_live.lock"):
        with pytest.raises(ModelError, match="实机任务"):
            lib.install("demo", second)
    with monkeypatch.context() as patch:
        patch.setattr(lib, "_recover", lambda db: None)

        def interrupted(*args):
            raise OSError("simulated crash")

        patch.setattr(lib, "_remember", interrupted)
        with pytest.raises(OSError, match="simulated crash"):
            lib.install("demo", second)
    assert lib.swap.exists()
    restarted = ModelLibrary(lib.root)
    restarted.recover_before_start()
    restarted.verify("demo")
    assert restarted.list()["models"][0]["installed"] == "1"
    assert (lib.models / "demo.item.npz").is_file()
    assert not lib.swap.exists()


def test_fake_offline_catalog_and_parallel_writer_blocked(sandbox):
    lib, src = sandbox
    raw = (src / "catalog.json").read_bytes()
    (src / "catalog.json").write_bytes(raw + b" ")
    with pytest.raises(ModelError, match="未经本机确认"):
        lib.sync(src)
    with lib.writing(), pytest.raises(ModelError, match="正忙"):
        lib.sync(src)


@pytest.mark.parametrize("invalid", ["../payload", "D:/out", r"foo\bar", "nul", "a..", "CON.json"])
def test_catalog_rejects_nonportable_paths(sandbox, invalid):
    _, src = sandbox
    doc = json.loads((src / "catalog.json").read_bytes())
    entries = next(iter(doc["parts"].values()))["entries"]
    entries[invalid] = entries.pop(next(iter(entries)))
    with pytest.raises(ModelError):
        catalog.parse_catalog(json.dumps(doc).encode())


def test_no_unknown_native_program_or_injected_component():
    key = "alphaark"
    hashes = {key + "/manifest.json": "0" * 64, key + "/alphaark_cpu.exe": "0" * 64}
    item = dict(name=key, version="1", adapter="alphaark", description="CPU", files=hashes)
    with pytest.raises(ModelError, match="引擎"):
        catalog.check_model(key, item)
    hashes[key + "/alphaark_cpu.exe"] = catalog.RUNNERS[key]
    hashes[key + "/foo.dll"] = "0" * 64
    with pytest.raises(ModelError, match="不受支持"):
        catalog.check_model(key, item)


def test_reserved_inference_routes_rejected_before_download(sandbox):
    lib, _ = sandbox
    with pytest.raises(ModelError, match="ID"):
        lib.install("../model")
    with pytest.raises(ModelError, match="保留"):
        catalog.check_model("local_alphaark", dict(
            name="test", version="1", adapter="onnx", description="test",
            files={"local_alphaark.onnx": "0" * 64}))


def test_unregistered_onnx_rejected_before_activation(tmp_path):
    lib = ModelLibrary(tmp_path / "app")
    fake = tmp_path / "fake.onnx"
    fake.write_bytes(b"not an ONNX graph")
    with pytest.raises(ModelError, match="适配检查失败"):
        lib.import_onnx(fake, "my_model", "1", "test")
    assert not lib.models.exists()
    assert not lib.onnx_entries()


def test_local_onnx_sidecars_and_no_silent_version_rewrite(sandbox, tmp_path):
    lib, _ = sandbox
    local = tmp_path / "trial.onnx"
    local.write_bytes(b"abc")
    local.with_suffix(".facing.npz").write_bytes(b"head")
    lib.import_onnx(local, "team", "v1", "test")
    assert (lib.models / "local_team.facing.npz").read_bytes() == b"head"
    local.write_bytes(b"new")
    with pytest.raises(ModelError, match="同一版本"):
        lib.import_onnx(local, "team", "v1", "test")
    lib.import_onnx(local, "team", "v2", "test")
    lib.use("local_team", "v1")
    assert (lib.models / "local_team.onnx").read_bytes() == b"abc"


def test_user_edits_do_not_poison_other_profiles_or_history(sandbox):
    lib, src = sandbox
    lib.install("demo", src)
    lib.install("other", src)
    head = lib.models / "demo.facing.npz"
    head.write_bytes(b"locally fine-tuned")
    assert (lib.models / "other.facing.npz").read_bytes() == b"shared"
    assert lib.cached(hashlib.sha256(b"shared").hexdigest())
    with pytest.raises(ModelError, match="保护"):
        lib.install("demo", src)
    assert head.read_bytes() == b"locally fine-tuned"


@pytest.mark.parametrize("entry", ["../escape", "demo.onnx"])
def test_corrupt_inner_content_rejected_even_if_outer_zip_hash_matches(sandbox, entry):
    lib, src = sandbox
    doc = json.loads((src / "catalog.json").read_bytes())
    asset = src / "demo.zip"
    part = doc["parts"][asset.name]
    with zipfile.ZipFile(asset, "w") as z:
        for name, (_, size) in part["entries"].items():
            z.writestr(entry if name == "demo.onnx" else name, b"x" * size)
    part.update(size=asset.stat().st_size, sha256=digest(asset))
    lib.objects.mkdir(parents=True)
    with pytest.raises(ModelError):
        catalog.unpack(asset, part, lib.objects, lib.home)
    assert not (lib.home.parent / "escape").exists()


def test_shared_data_does_not_require_the_original_runner(tmp_path):
    data = tmp_path / "alphaark_carry_v23" / "data"
    data.mkdir(parents=True)
    for name in ("bands.json", "choices.json", "items.json"):
        (data / name).write_text("{}")
    assert catalog.shared_data(tmp_path, "bands.json") == data
    assert catalog.shared_data(tmp_path, "choices.json", "items.json") == data
    assert catalog.shared_data(tmp_path, "missing.json") == tmp_path / "alphaark" / "data"


def test_imported_onnx_is_listed_with_bundled_models_but_unregistered_files_are_not(sandbox):
    from web_ui import StrongholdWebController

    lib, src = sandbox
    lib.install("demo", src)
    (lib.models / "unknown.onnx").write_bytes(b"ignore")
    controller = StrongholdWebController(lib.root)
    assert [x["id"] for x in controller.list_available_models()] == ["models/demo.onnx"]
    assert controller.list_coop_models()[0]["id"] == "models/demo.onnx"
    assert controller._resolve_allowed_model_rel("models/demo.onnx") == "models/demo.onnx"
    (lib.root / "alphaark.only").touch()
    assert not controller.list_available_models()
    with pytest.raises(ModelError, match="精简版"):
        lib.install("demo", src)


def test_version_switch_releases_idle_sessions_and_refuses_active_tasks(sandbox, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import threading
    from web_ui import StrongholdWebController

    lib, _ = sandbox
    controller = StrongholdWebController(lib.root)
    runner = Mock()
    cached = SimpleNamespace(is_alphaark=True, runner=runner)
    shadow = SimpleNamespace(_brains={"old": cached}, _active_brain=cached)
    controller._shadow_controller = shadow
    controller._attached_controller = object()
    payload = {"action": "use", "id": "demo", "version": "1"}
    assert not controller.start_model_job(payload)[0]
    runner.close.assert_not_called()
    controller._attached_controller = None
    completed = threading.Event()
    monkeypatch.setattr(controller.library, "use", lambda *_: completed.set() or "ok")
    assert controller.start_model_job(payload)[0]
    assert completed.wait(timeout=2)
    runner.close.assert_called_once()
    assert not shadow._brains and shadow._active_brain is None

def test_empty_on_demand_app_redirects_onnx_starts_to_library(tmp_path):
    from web_ui import StrongholdWebController

    (tmp_path / "models.on-demand").touch()
    controller = StrongholdWebController(tmp_path)
    assert controller.get_meta()["models_on_demand"]
    assert controller.list_available_models() == controller.list_coop_models() == []
    for model in ("", "models/missing.onnx"):
        ok, message = controller.start_task(
            {"mode": "auto", "brain": "onnx", "model_path": model, "decision_mode": "assisted"})
        assert not ok and "模型库" in message
    assert controller._proc is None


@pytest.mark.parametrize("key", ["solo20_junge_tiny3", "solo20_tiny3_recruit", "solo20_tiny3_facing"])
def test_retired_model_stays_on_disk_but_cannot_be_selected_or_reinstalled(sandbox, key):
    lib, src = sandbox
    raw = json.loads((src / "catalog.json").read_bytes())
    item = raw["models"].pop("demo")
    item["files"] = {path.replace("demo", key): value for path, value in item["files"].items()}
    raw["models"][key] = item
    # Simulate a local catalog snapshot and installed release from the previous client.
    lib.models.mkdir(parents=True)
    for name in item["files"]:
        (lib.models / name).write_bytes(b"keep this file")
    with lib.connect() as db, db:
        db.execute("INSERT INTO catalog VALUES(1,?)", (json.dumps(raw).encode(),))
        lib._remember(db, key, item)
    assert [m["id"] for m in lib.list()["models"]] == ["other"]
    assert lib.onnx_entries() == {}
    for command in (lambda: lib.install(key), lambda: lib.verify(key), lambda: lib.use(key, "1")):
        with pytest.raises(ModelError, match="已下架"):
            command()
    for mode in ("solo", "coop"):
        with pytest.raises(ModelError, match="已下架"):
            lib.check_play_mode("models/" + key.upper() + ".ONNX", mode, verify_files=True)
    # A normal catalog update must not reintroduce the retired active row.
    raw = json.loads((src / "catalog.json").read_bytes())
    raw["sequence"] = 2
    new_catalog = json.dumps(raw).encode()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog, "download", lambda _, dest, *args: dest.write_bytes(new_catalog))
        lib.sync()
    assert {m["id"] for m in lib.list()["models"]} == {"demo", "other"}
    with lib.connect() as db:
        assert lib.versions(db, key)["1"] == item
    for name in item["files"]:
        assert (lib.models / name).read_bytes() == b"keep this file"


def test_cli_and_library_community_install_and_verify(tmp_path, monkeypatch, capsys):
    import model_library as cli
    from web_ui import StrongholdWebController
    from types import SimpleNamespace
    from unittest.mock import Mock
    import threading

    app_dir = tmp_path / "app"
    cache_dir = tmp_path / "cache"
    payload_bytes = b"community-demo-weights"
    sha = hashlib.sha256(payload_bytes).hexdigest()
    cached_file = cache_dir / "demo_pack" / "data" / "weights.bin"
    cached_file.parent.mkdir(parents=True)
    cached_file.write_bytes(payload_bytes)
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_dir))

    raw = json.dumps({
        "schema": 1,
        "updated_at_utc": "2026-12-28T00:00:00Z",
        "pack_count": 1,
        "packs": [{
            "pack_id": "demo_pack",
            "name": "社区测试包",
            "source_repo": "author/demo",
            "release_tag": "v1.0.0",
            "integration_mode": "pytorch_checkpoint",
            "auto_download_default": True,
            "code_license": "MIT",
            "weights_license": "MIT",
            "runtime_notes": "社区复用测试",
            "files": [{
                "local_relpath": "data/weights.bin",
                "size_bytes": len(payload_bytes),
                "sha256": sha,
                "url": "https://github.com/author/demo/releases/download/v1.0.0/weights.bin",
            }],
        }],
    }).encode("utf-8")

    monkeypatch.setattr(catalog, "download", lambda *args: pytest.fail("unexpected network access"))
    monkeypatch.setattr(catalog, "download_community", lambda *args: pytest.fail("unexpected network access"))

    lib = ModelLibrary(app_dir)
    with lib.connect() as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS model_feeds (source TEXT PRIMARY KEY, "
            "checked INTEGER, body BLOB, seen TEXT)"
        )
        db.execute(
            "INSERT OR REPLACE INTO model_feeds VALUES(?,?,?,?)",
            ("community", 1735344000, raw, "{}"),
        )

    listed = lib.community_list()
    assert len(listed) == 1
    assert listed[0]["id"] == "demo_pack"
    assert listed[0]["status"] == "reusable_local"
    assert listed[0]["reusable_bytes"] == len(payload_bytes)
    assert listed[0]["download_bytes"] == 0
    serialized = json.dumps(listed, ensure_ascii=False)
    assert "https://" not in serialized
    assert str(cache_dir) not in serialized

    install_msg = lib.community_install("demo_pack")
    assert "落盘" in install_msg
    listed_after = lib.community_list()
    assert listed_after[0]["status"] == "installed_weights_only"
    assert listed_after[0]["installed"] is True

    verify_msg = lib.community_verify("demo_pack")
    assert "校验通过" in verify_msg

    # CLI 子命令验证（复用临时 app_dir，不触碰真实工作树）。
    monkeypatch.setattr(cli, "ROOT", app_dir)
    for argv, expected in (
        (["model_library.py", "community-list"], '"id": "demo_pack"'),
        (["model_library.py", "community-install", "demo_pack"], "落盘"),
        (["model_library.py", "community-verify", "demo_pack"], "校验通过"),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
        assert expected in capsys.readouterr().out

    # start_model_job 路由白名单、超长 ID 拒绝、实机锁与闲置原生会话释放。
    ctrl = StrongholdWebController(app_dir)
    assert not ctrl.start_model_job({"action": "community_install", "id": "a" * 121})[0]
    assert not ctrl.start_model_job({"action": "community_install", "id": "demo_pack", "url": "https://evil"})[0]
    ctrl._attached_controller = object()
    assert not ctrl.start_model_job({"action": "community_install", "id": "demo_pack"})[0]
    assert not ctrl.start_model_job({"action": "community_verify", "id": "demo_pack"})[0]
    ctrl._attached_controller = None
    runner = Mock()
    cached_brain = SimpleNamespace(is_alphaark=True, runner=runner)
    shadow = SimpleNamespace(_brains={"old": cached_brain}, _active_brain=cached_brain)
    ctrl._shadow_controller = shadow
    done = threading.Event()
    monkeypatch.setattr(ctrl.library, "community_install", lambda k, report=None: done.set() or f"ok:{k}")
    assert ctrl.start_model_job({"action": "community_install", "id": "demo_pack"})[0]
    assert done.wait(timeout=2)
    runner.close.assert_called_once()
    assert not shadow._brains and shadow._active_brain is None

    # alphaark.only 精简版必须拒绝社区安装与校验。
    (app_dir / "alphaark.only").touch()
    assert lib.community_list() == []
    with pytest.raises(ModelError, match="精简版"):
        lib.community_install("demo_pack")
    with pytest.raises(ModelError, match="精简版"):
        lib.community_verify("demo_pack")
