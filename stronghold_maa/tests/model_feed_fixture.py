"""Small synthetic catalogs shared by the model store and desktop UI tests."""
import hashlib
import json


def official(sequence=1, version="1", *, add=False):
    models, entries = {}, {}
    for key in ("demo", "other") if add else ("demo",):
        filename = key + ".onnx"
        sha = hashlib.sha256((key + version).encode()).hexdigest()
        models[key] = dict(name=key, description="test", adapter="onnx", version=version,
                           files={filename: sha})
        entries[filename] = [sha, 5]
    parts = {"demo.zip": dict(tag="test", sha256="c" * 64, size=8, entries=entries)}
    return json.dumps(dict(schema=1, game="2.8.01", sequence=sequence, models=models, parts=parts)).encode()


def install_demo(lib):
    raw = official()
    lib.models.mkdir(exist_ok=True, parents=True)
    (lib.models / "demo.onnx").write_bytes(b"demo1")
    with lib.connect() as db, db:
        db.execute("INSERT INTO catalog VALUES(1,?)", (raw,))
        lib._remember(db, "demo", json.loads(raw)["models"]["demo"])


def community(sha="a" * 64, day="12", **changes):
    pack = dict(pack_id="sample", name="<img src=x> 示例", source_repo="author/project",
                release_tag="main", integration_mode="onnx_maa_classify", auto_download_default=True,
                files=[dict(local_relpath="data/model", size_bytes=5, sha256=sha, url="file:///private")])
    pack.update(changes)
    return json.dumps(dict(schema=1, updated_at_utc=f"2026-12-{day}T00:00:00Z",
                           pack_count=1, packs=[pack])).encode()
