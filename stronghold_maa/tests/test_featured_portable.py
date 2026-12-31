"""The offline model package must never import an installation or an unpinned file."""
import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from scripts import build_featured_portable as featured
from scripts import featured_uabq


def sha(data):
    return hashlib.sha256(data).hexdigest()


def models(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, data in entries:
            z.writestr(name, data)
    return zipfile.ZipFile(stream)


def test_only_pinned_files_are_staged(tmp_path):
    entries = [("full/stronghold_maa/models/test.bin", b"model"), ("full/runtime/verify.py", b"pass"),
               ("full/debug/log", b"log"), ("full/settings.json", b"settings"),
               ("full/stronghold_maa/model_library/models.sqlite3", b"private"),
               ("../test.bin", b"unknown")]
    pins = {name.split("/", 1)[1]: sha(data) for name, data in entries[:2]}
    with models(entries) as archive:
        featured.stage_models(archive, tmp_path, pins)
    assert {p.relative_to(tmp_path).as_posix(): sha(p.read_bytes())
            for p in tmp_path.rglob("*") if p.is_file()} == pins


@pytest.mark.parametrize("name", list(featured_uabq.ORIGINAL))
def test_featured_gpu_requires_known_input_and_exact_output(tmp_path, monkeypatch, name):
    # Only the insertion points are synthetic. No model package is required.
    if name == featured_uabq.RUNTIME:
        src = """def setup(self):
                self._place_net, self._place_cfg, _ = None, None, None
"""
    else:
        econ = name == featured_uabq.ECON
        cls = "NumpySteerableEconNet" if econ else "NumpyAutoregressivePlaceNetV8"
        src = f"""class {cls}:
    def __init__(self):
        self.sd: dict = {{}}

    def run(self):
        h = {"x" if econ else "seq"}
        h = cpu_encoder(h)

        gg = _linear(g_cat, w)
        pl_logits = np.where(mask, gg, 0)
"""
    raw = src.encode()
    changed = featured_uabq.enable_gpu(name, raw)
    compile(changed, name, "exec")
    assert b"gpu_encoder" in changed
    if name == featured_uabq.PLACE:
        assert changed.index(b"gpu_head.score") < changed.index(b"pl_logits = np.where")
    if name != featured_uabq.RUNTIME:
        assert changed.count(b"cpu_encoder(h)") == 1
    assert featured.read_pins()[name] != featured_uabq.ORIGINAL[name]
    monkeypatch.setitem(featured_uabq.ORIGINAL, name, sha(raw))
    for prefix, data in (("old", raw), ("new", changed)):
        with models([("full/" + name, data)]) as archive:
            featured.stage_models(archive, tmp_path / prefix, {name: sha(changed)})
        assert (tmp_path / prefix / name).read_bytes() == changed
    for prefix, data, expected in (("unknown", raw + b" ", sha(changed)), ("stale", raw, sha(raw))):
        with models([("full/" + name, data)]) as archive, pytest.raises(ValueError):
            featured.stage_models(archive, tmp_path / prefix, {name: expected})


@pytest.mark.parametrize("corrupt", [False, True])
def test_featured_graphs_are_pinned_and_checked_in_zip(tmp_path, corrupt):
    stage = tmp_path / "stage"
    featured.stage_graphs(stage)
    files = {p.relative_to(stage).as_posix(): p.read_bytes() for p in stage.rglob("*.json")}
    assert {Path(name).stem for name in files} == {"econ", "place", "head"}
    assert {name: sha(data) for name, data in files.items()} == featured.GRAPHS
    if corrupt:
        files[next(iter(files))] += b" "
    files[featured.INVENTORY] = b"{}"
    files[featured.MARKER] = b"1"
    files["60个策略技能表.md"] = (featured.full.MAA / "docs/策略技能表.md").read_bytes()
    archive = tmp_path / "full.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, data in files.items():
            z.writestr(featured.portable.FULL_EXPERIENCE_DIR + "/" + name, data)
    pins = {featured.INVENTORY: sha(b"{}")}
    if corrupt:
        with pytest.raises(ValueError, match="uabq_graphs"):
            featured.verify_files(archive, pins)
    else:
        featured.verify_files(archive, pins)


@pytest.mark.parametrize("name", ["runtime/check_apupai.py", "模型许可/附加模型说明.md"])
def test_model_version_labels_require_exact_input_and_output(tmp_path, monkeypatch, name):
    legacy, before, after = featured._OLD_LABELS[name]
    assert legacy != featured.read_pins()[name]
    source, updated = before.encode(), after.encode()
    monkeypatch.setitem(featured._OLD_LABELS, name, (sha(source), before, after))
    pins = {name: sha(updated)}
    for case, raw in (("prior", source), ("current", updated)):
        with models([("input/" + name, raw)]) as archive:
            featured.stage_models(archive, tmp_path / case, pins)
        assert (tmp_path / case / name).read_bytes() == updated
    with models([("input/" + name, source + b" ")]) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path / "unknown", pins)
    with models([("input/" + name, source)]) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path / "wrong-pin", {name: legacy})


@pytest.mark.parametrize("case", ["renamed", "changed", "missing", "collision", "duplicate", "mixed"])
def test_incomplete_or_ambiguous_input_is_rejected(tmp_path, case):
    pins = {"a": sha(b"one"), "b": sha(b"two")}
    entries = [("full/a", b"one"), ("full/b", b"two")]
    if case == "renamed":
        entries[0] = ("full/A", b"one")
    elif case == "changed":
        entries[0] = ("full/a", b"new")
    elif case == "missing":
        entries.pop()
    elif case == "collision":
        (tmp_path / "b").write_bytes(b"program")
    elif case == "duplicate":
        entries.append(("full/A", b"one"))
    elif case == "mixed":
        entries[0] = ("other/a", b"one")
    with models(entries) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path, pins)
    if case == "collision":
        assert (tmp_path / "b").read_bytes() == b"program"


@pytest.mark.parametrize("package", [featured.portable.FULL_EXPERIENCE_DIR, featured.portable.ON_DEMAND_DIR])
@pytest.mark.parametrize("leaf", ["models.sqlite3", "packed-v1", "new.sqlite3", "private.shmodel"])
def test_unapproved_model_database_fails_audit(tmp_path, package, leaf):
    archive = tmp_path / "pack.zip"
    info = zipfile.ZipInfo(f"{package}/stronghold_maa/model_library/{leaf}", featured.portable.NEUTRAL_ZIP_TIME)
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(info, b"altered")
    with pytest.raises(SystemExit):
        featured.portable.audit_release_zip(archive, package, allow_desktop=True)


def test_six_models_experiment_and_advice_are_pinned():
    pins = featured.read_pins()
    assert {Path(n).parent.name for n in pins if n.startswith("stronghold_maa/models/")
            and n.endswith("/manifest.json")} == {
                "alphaark_v040", "alphaark_rain_hs5", "metav3_split_d2",
                "uabq_gf_split", "uabq_gf_v07_exp", "siracusa_v23", "victoria_v1",
            }
    assert pins["stronghold_maa/models/uabq_gf_split/manifest.json"] == (
        "58ac0ca82ee8c7f9aff481fd46097a707304c3fa2ae6bd7da5e84024919ad7b5")
    prefix = "stronghold_maa/models/uabq_gf_v07_exp/"
    assert {name.removeprefix(prefix) for name in pins if name.startswith(prefix)} == {
        "manifest.json", "uabq_gf_econ.json", "uabq_gf_econ.npz"}
    assert pins[prefix + "manifest.json"] == (
        "c93d56fa24bdc3ac6a7c01360675566c357fa8d3438c266277a8db55288ded6e")
    assert {"runtime/check_apupai.py", "stronghold_maa/agent/_bundled_policy.py",
            "stronghold_maa/agent/uabq_gf_runtime.py", "模型自检.cmd", featured.INVENTORY} <= pins.keys()
    guide = featured.guide(featured.portable.FULL_EXPERIENCE_VERSION)
    for item in ("啊噗噜派 0.6", "啊噗噜派 0.7（实验版）", "思考档位", "全量 OCR", "影子继续", "自动重启",
                 "模型自检.cmd", "联机自动托管", "偏好不可用", "只看本次补测"):
        assert item in guide


@pytest.mark.parametrize("fault", ["none", "modified", "renamed"])
def test_upstream_path_replacement_is_allowed_only_in_the_verified_rebuild_script(tmp_path, fault):
    source = featured.full.MAA / "scripts/build_stronghold_engine.py"
    package = featured.portable.ON_DEMAND_DIR
    archive = tmp_path / "engine.zip"
    leaf = "other.py" if fault == "renamed" else source.name
    name = f"{package}/stronghold_maa/engine_build/{leaf}"
    data = source.read_bytes() + (b"\n# other build\n" if fault == "modified" else b"")
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(zipfile.ZipInfo(name, featured.portable.NEUTRAL_ZIP_TIME), data)
    if fault == "none":
        featured.portable.audit_release_zip(archive, package, allow_desktop=True)
    else:
        with pytest.raises(SystemExit):
            featured.portable.audit_release_zip(archive, package, allow_desktop=True)
