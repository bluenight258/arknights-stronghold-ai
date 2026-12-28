"""The local exchange format must not depend on a GitHub catalog or game."""
import io
import json
from pathlib import Path
import stat
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import model_adapters, model_catalog, model_upload
from agent.model_catalog import ModelError, digest
from agent.model_library import ModelLibrary
from agent.model_packages import check_package, pack_onnx, read_package
from policy_fixture import policy_bytes


@pytest.fixture
def package(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(model_catalog, "download", lambda *a: pytest.fail("network not expected"))
    policy = tmp_path / "训练.onnx"
    policy.write_bytes(policy_bytes())
    (tmp_path / "训练.pt").write_bytes(b"private")
    (tmp_path / "run.py").write_text("private")
    output = tmp_path / "v1.shmodel"
    sha = pack_onnx(policy, output, "demo", "v1", "演示", "作者的说明", "作者")
    assert sha == digest(output)
    return output


def test_package_is_reproducible_and_never_overwrites(package, tmp_path):
    policy = tmp_path / "训练.onnx"
    other = tmp_path / "v1-copy.shmodel"
    pack_onnx(policy, other, "demo", "v1", "演示", "作者的说明", "作者")
    assert package.read_bytes() == other.read_bytes()
    with zipfile.ZipFile(package) as zf:
        assert set(zf.namelist()) == {"model.json", "model.onnx"}
        assert str(tmp_path).encode() not in zf.read("model.json")
    with pytest.raises(ModelError, match="尚不存在"):
        pack_onnx(policy, package, "new", "v2")
    assert digest(package) == digest(other)


def test_check_then_import_and_revert_across_interfaces(package, tmp_path):
    lib = ModelLibrary(tmp_path / "program")
    report = check_package(package, digest(package))
    assert not lib.db.exists()
    assert report["interface"]["encoder"] == "V8"
    assert report["id"] == "local_demo" and report["author"] == "作者"
    with pytest.raises(ModelError, match="摘要"):
        lib.import_package(package, "0" * 64)
    lib.import_package(package, report["sha256"])
    policy = tmp_path / "训练.onnx"
    policy.write_bytes(policy_bytes(879, 28, 9))
    second = tmp_path / "v2.shmodel"
    pack_onnx(policy, second, "demo", "v2", "改版")
    lib.import_package(second)
    row = lib.list()["models"][0]
    assert row["versions"] == ["v2", "v1"] and not row["published"]
    assert row["interface"]["encoder"] == "V6"
    lib.use(report["id"], "v1")
    lib.verify(report["id"])
    restored = lib.list()["models"][0]
    assert restored["author"] == "作者" and restored["name"] == "演示"
    assert restored["interface"] == report["interface"]
    assert (lib.models / "local_demo.onnx").read_bytes() == policy_bytes()


def test_preview_inspects_only_metadata_and_binds_the_file(package, monkeypatch, tmp_path):
    monkeypatch.setattr(model_adapters, "validate", lambda *a: pytest.fail("inference during preview"))
    summary = model_upload.preview_package(package)
    assert summary["files"] == ["local_demo.onnx"] and summary["id"] == "local_demo"
    package.write_bytes(package.read_bytes() + b"changed")
    with pytest.raises(ModelError, match="摘要"):
        read_package(package, tmp_path, summary["sha256"])
    assert not (tmp_path / "local_demo.onnx").exists()


@pytest.mark.parametrize("issue", [
    "extra", "traversal", "link", "damaged", "forged", "game", "engine", "duplicate", "flag",
    "bad-id", "invalid-hash", "oversize", "missing", "nested", "control", "json-duplicate",
])
def test_invalid_packages_fail_before_inference(package, tmp_path, issue, monkeypatch):
    monkeypatch.setattr(model_adapters, "validate", lambda *a: pytest.fail("unsafe model reached ORT"))
    with zipfile.ZipFile(package) as z:
        model = z.read("model.onnx")
        manifest = json.loads(z.read("model.json"))
    if issue == "game":
        manifest["game"] = "other"
    elif issue == "engine":
        manifest["adapter"] = "alphaark"
    elif issue == "flag":
        manifest["launch"] = "run.py"
    elif issue == "bad-id":
        manifest["id"] = "../escape"
    elif issue == "forged":
        manifest["files"]["model.onnx"] = "0" * 64
    elif issue == "invalid-hash":
        manifest["files"]["model.onnx"] = {}
    elif issue == "nested":
        manifest["files"]["../payload"] = "0" * 64
    elif issue == "control":
        manifest["name"] = "隐藏\u202e文件"
    raw = json.dumps(manifest).encode()
    if issue == "json-duplicate":
        raw = b'{"schema":1,' + raw[1:]
    if issue == "oversize":
        raw += b" " * 8192
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("model.json", raw)
        if issue != "missing":
            info = zipfile.ZipInfo("model.onnx")
            if issue == "link":
                info.external_attr = stat.S_IFLNK << 16
            z.writestr(info, model if issue != "damaged" else b"bad")
        if issue == "extra":
            z.writestr("launch.exe", b"no")
        if issue == "traversal":
            z.writestr("../escape", b"no")
        if issue == "duplicate":
            with pytest.warns(UserWarning):
                z.writestr("model.onnx", model)
    lib = ModelLibrary(tmp_path / "program")
    with pytest.raises(ModelError):
        lib.import_package(package)
    assert not lib.models.exists()
    assert not lib.onnx_entries()
    assert not (tmp_path / "escape").exists()


def test_upload_accepts_only_declared_fixed_file_slots():
    header = dict(kind="onnx", id="mine", name="自用", version="1", sizes=[1, 2, 3])
    body = json.dumps(header).encode() + b"\nabbccc"
    with model_upload.receive(io.BytesIO(body), len(body), preview=False) as (path, meta):
        assert meta == header
        assert path.read_bytes() == b"a"
        assert path.with_suffix(".facing.npz").read_bytes() == b"bb"
        assert path.with_suffix(".item.npz").read_bytes() == b"ccc"
    assert not path.exists()
    for change in ({"path": "x"}, {"sizes": [1, 0, 5]}, {"sizes": [True, 2, 3]},
                   {"sizes": [2, 4, 1]}, {"sizes": [6]}, {"sizes": [6, -1, 1]}):
        raw = json.dumps(header | change).encode() + b"\nabbccc"
        with pytest.raises(ModelError):
            with model_upload.receive(io.BytesIO(raw), len(raw), preview=False):
                pytest.fail("bad upload accepted")
    with pytest.raises(ModelError, match="中断"):
        with model_upload.receive(io.BytesIO(body[:-1]), len(body), preview=False):
            pytest.fail("truncated upload accepted")

@pytest.mark.parametrize("mode,other", [("coop", "solo"), ("solo", "coop")])
def test_scope_follows_version_and_rejects_incompatible_saved_selections(tmp_path, mode, other):
    from types import SimpleNamespace
    from web_ui import StrongholdWebController

    path = tmp_path / "policy.onnx"
    path.write_bytes(policy_bytes())
    app = tmp_path / "app"
    lib = ModelLibrary(app)
    lib.import_onnx(path, "team", "1", "专用", mode)
    assert lib.list()["models"][0]["play_mode"] == mode
    with pytest.raises(ModelError, match="同一版本"):
        lib.import_onnx(path, "team", "1", "专用", other)
    ctrl = StrongholdWebController(app)
    selected = "models/local_team.onnx"
    meta = ctrl.get_meta()
    assert not meta["universal_models"]
    assert bool(meta["models"]) == (mode == "solo")
    assert bool(meta["coop_models"]) == (mode == "coop")
    entry = (meta["models"] or meta["coop_models"])[0]
    assert entry["supports_solo"] == (mode == "solo")
    assert entry["supports_coop"] == (mode == "coop")
    request = {"mode": "auto", "brain": "onnx", "model_path": selected, "play_mode": other}
    ok, message = ctrl.start_task(request)
    assert not ok and "仅支持" in message
    with pytest.raises(ModelError, match="仅支持"):
        ctrl._resolve_predict_brain(SimpleNamespace(), request)
    lib.check_play_mode(selected, mode, verify_files=True)
    with pytest.raises(ModelError, match="仅支持"):
        lib.check_play_mode(app / selected, other)
    package = tmp_path / "changed.shmodel"
    pack_onnx(path, package, "team", "2", play_mode=other)
    lib.import_package(package)
    assert lib.list()["models"][0]["play_mode"] == other
    lib.use("local_team", "1")
    assert lib.list()["models"][0]["play_mode"] == mode
    (app / selected).write_bytes(b"changed after installation")
    with pytest.raises(ModelError, match="更改"):
        lib.check_play_mode(selected, mode, verify_files=True)


def test_single_validation_and_no_caching_on_failure(tmp_path, monkeypatch):
    from unittest.mock import Mock

    policy = tmp_path / "policy.onnx"
    policy.write_bytes(policy_bytes())
    lib = ModelLibrary(tmp_path / "stage")
    check = Mock(side_effect=ModelError("bad policy"))
    monkeypatch.setattr(model_adapters, "validate", check)
    with pytest.raises(ModelError, match="bad policy"):
        lib.import_onnx(policy, "demo", "1")
    assert not list(lib.objects.iterdir())
    assert not lib.models.exists()
    check.reset_mock()
    check.side_effect = None
    check.return_value = None
    lib.import_onnx(policy, "demo", "1")
    check.assert_called_once()

def test_cli_preflight_blocks_wrong_mode_modified_payload_and_empty_on_demand(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import run_live

    lib = ModelLibrary(tmp_path / "app")
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(policy_bytes())
    lib.import_onnx(policy, "team", "1", "专用", "solo")
    fake = SimpleNamespace(set_play_mode=lambda *_: None, configure_runtime_lock=lambda **k: None,
                           _get_brain=lambda *a, **k: SimpleNamespace(session=None))
    monkeypatch.setattr(run_live, "_ROOT", lib.root)
    monkeypatch.setattr(run_live, "StrongholdAgentController", lambda: fake)
    monkeypatch.setattr(run_live, "_discover_targets", lambda **k: pytest.fail("device discovery"))
    choice = "models/local_team.onnx"
    assert run_live.run_task("auto", model_path=choice, play_mode="coop") == 4
    assert "仅支持单人" in capsys.readouterr().out
    (lib.root / choice).write_bytes(b"other")
    assert run_live.run_task("auto", model_path=choice) == 4
    assert "已更改" in capsys.readouterr().out
    (lib.root / "models.on-demand").touch()
    assert run_live.run_task("auto", model_path="models/missing.onnx", decision_mode="assisted") == 4
    assert "按需版未加载" in capsys.readouterr().out
