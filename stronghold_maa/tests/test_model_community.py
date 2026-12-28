"""社区模型安装表、本地零重复下载复用与强校验引擎单元测试。"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import model_catalog as catalog
from agent import model_community as mc
from agent.model_library import ModelLibrary


def _varint(value: int) -> bytes:
    """将非负整数编码为 protobuf varint。"""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_field(number: int, wire_type: int, payload: bytes) -> bytes:
    """封装单个 protobuf 字段。"""
    tag = _varint((number << 3) | wire_type)
    if wire_type == 0:
        return tag + payload
    if wire_type == 2:
        return tag + _varint(len(payload)) + payload
    raise ValueError(f"unsupported wire type: {wire_type}")


def _tiny_identity_onnx() -> bytes:
    """构造最小合法 ONNX 模型字节（Identity: rgb[1,2] -> logits[1,2]），供真实 CPU 推理会话验证。"""
    def dim(value: int) -> bytes:
        return _pb_field(1, 0, _varint(value))

    def tensor_value_info(name: str, dims: tuple[int, ...]) -> bytes:
        shape = b"".join(_pb_field(1, 2, dim(d)) for d in dims)
        tensor_type = _pb_field(1, 0, _varint(1)) + _pb_field(2, 2, shape)  # FLOAT = 1
        type_proto = _pb_field(1, 2, tensor_type)
        return _pb_field(1, 2, name.encode("utf-8")) + _pb_field(2, 2, type_proto)

    node = (
        _pb_field(1, 2, b"rgb")
        + _pb_field(2, 2, b"logits")
        + _pb_field(4, 2, b"Identity")
    )
    graph = (
        _pb_field(1, 2, node)
        + _pb_field(2, 2, b"tiny_identity")
        + _pb_field(11, 2, tensor_value_info("rgb", (1, 2)))
        + _pb_field(12, 2, tensor_value_info("logits", (1, 2)))
    )
    opset = _pb_field(1, 2, b"") + _pb_field(2, 0, _varint(17))
    return (
        _pb_field(1, 0, _varint(8))  # ir_version = 8
        + _pb_field(7, 2, graph)
        + _pb_field(8, 2, opset)
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_manifest(packs: list[dict], day: str = "28") -> bytes:
    return json.dumps({
        "schema": 1,
        "updated_at_utc": f"2026-12-{day}T00:00:00Z",
        "pack_count": len(packs),
        "packs": packs,
    }).encode("utf-8")


def _make_pack(
    pack_id: str,
    files: list[dict],
    *,
    mode: str = "pytorch_checkpoint",
    auto_download_default: bool = True,
    code_license: str = "MIT",
    release_tag: str = "v1.0.0",
) -> dict:
    return {
        "pack_id": pack_id,
        "name": f"测试包 {pack_id}",
        "source_repo": "author/project",
        "release_tag": release_tag,
        "integration_mode": mode,
        "auto_download_default": auto_download_default,
        "code_license": code_license,
        "weights_license": "MIT" if auto_download_default else "未声明",
        "runtime_notes": "单元测试用模拟权重包",
        "files": files,
    }


def _file_entry(rel: str, data: bytes, *, sha: str | None = None, url: str = "") -> dict:
    if not url:
        url = f"https://github.com/author/project/releases/download/v1.0.0/{Path(rel).name}"
    return {
        "local_relpath": rel,
        "size_bytes": len(data),
        "sha256": _sha256(data) if sha is None else sha,
        "url": url,
    }


def _seed_cache(cache_root: Path, pack_id: str, rel: str, data: bytes) -> Path:
    dest = cache_root / pack_id / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def test_zero_download_reuse_from_local_cache_populates_objects_and_sqlite(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    blob_a = b"alpha-weights-payload"
    blob_b = b'{"meta": 1}'
    pack_id = "demo_pt_pack"
    _seed_cache(cache_root, pack_id, "weights/model.pt", blob_a)
    _seed_cache(cache_root, pack_id, "meta.json", blob_b)
    raw = _make_manifest([
        _make_pack(pack_id, [
            _file_entry("weights/model.pt", blob_a),
            _file_entry("meta.json", blob_b),
        ]),
    ])
    total = len(blob_a) + len(blob_b)

    with store.connect() as db:
        before = mc.inspect_community_packs(store, db, raw)[pack_id]
        assert before["status"] == "reusable_local"
        assert before["installable"] is True
        assert before["installed"] is False
        assert before["reusable_bytes"] == total
        assert before["download_bytes"] == 0
        assert before["selectable_profile_id"] == ""
        assert before["play_mode"] == "aux"
        assert "url" not in before and "files" not in before
        assert str(cache_root) not in json.dumps(before, ensure_ascii=False)

        msg = mc.install_community_pack(store, db, raw, pack_id)
        assert isinstance(msg, str) and msg

        assert (store.objects / _sha256(blob_a)).read_bytes() == blob_a
        assert (store.objects / _sha256(blob_b)).read_bytes() == blob_b
        assert (store.home / "community" / pack_id / "weights" / "model.pt").read_bytes() == blob_a
        assert (store.home / "community" / pack_id / "meta.json").read_bytes() == blob_b

        installs = mc.list_community_installs(db)
        assert pack_id in installs
        assert installs[pack_id]["version"] == "v1.0.0"
        assert installs[pack_id]["installed_at"] > 0
        assert installs[pack_id]["verified_at"] >= installs[pack_id]["installed_at"]
        assert "http" not in json.dumps(installs[pack_id]["body"])

        vmsg = mc.verify_community_pack(store, db, raw, pack_id)
        assert isinstance(vmsg, str) and "校验通过" in vmsg

        after = mc.inspect_community_packs(store, db, raw)[pack_id]
        assert after["installed"] is True
        assert after["status"] == "installed_weights_only"
        assert after["reusable_bytes"] == total
        assert after["download_bytes"] == 0


def test_reuse_rejects_symlink_and_tampered_cache_without_polluting_objects(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    good_blob = b"good-weights-123456"
    other_blob = b"second-file-abcdef"
    tampered = bytearray(good_blob)
    tampered[0] ^= 0x01

    # 场景 A：缓存权重被篡改 1 字节
    pack_a = "tampered_pack"
    _seed_cache(cache_root, pack_a, "model.pt", bytes(tampered))
    raw_a = _make_manifest([_make_pack(pack_a, [_file_entry("model.pt", good_blob)])])

    with store.connect() as db:
        with pytest.raises(catalog.ModelError):
            mc.install_community_pack(store, db, raw_a, pack_a)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}
        assert not (store.home / "community" / pack_a).exists()

    # 场景 C：多文件包中首个文件合法、第二个文件被篡改，objects/ 仍必须零污染
    pack_c = "partial_tampered_pack"
    _seed_cache(cache_root, pack_c, "a.pt", good_blob)
    _seed_cache(cache_root, pack_c, "b.pt", bytes(bytearray(other_blob)[:-1] + b"X"))
    raw_c = _make_manifest([
        _make_pack(pack_c, [
            _file_entry("a.pt", good_blob),
            _file_entry("b.pt", other_blob),
        ]),
    ])
    with store.connect() as db:
        with pytest.raises(catalog.ModelError):
            mc.install_community_pack(store, db, raw_c, pack_c)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}

    # 场景 B：缓存文件为符号链接/联接点（先用 monkeypatch 必测，若系统支持 symlink 再补真实软链测试）
    pack_b = "symlink_pack"
    cached_b = _seed_cache(cache_root, pack_b, "sub/model.pt", good_blob)
    raw_b = _make_manifest([_make_pack(pack_b, [_file_entry("sub/model.pt", good_blob)])])
    real_plain = mc._plain

    def fake_plain(path: Path) -> bool:
        if path == cached_b:
            return False
        return real_plain(path)

    monkeypatch.setattr(mc, "_plain", fake_plain)
    with store.connect() as db:
        with pytest.raises(catalog.ModelError):
            mc.install_community_pack(store, db, raw_b, pack_b)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}
        assert not (store.home / "community" / pack_b).exists()

    monkeypatch.setattr(mc, "_plain", real_plain)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(good_blob)
    sym_target = cache_root / "real_symlink_pack" / "model.pt"
    sym_target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(outside, sym_target)
    except OSError:
        return
    raw_sym = _make_manifest([_make_pack("real_symlink_pack", [_file_entry("model.pt", good_blob)])])
    with store.connect() as db:
        with pytest.raises(catalog.ModelError):
            mc.install_community_pack(store, db, raw_sym, "real_symlink_pack")
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}


def test_unlicensed_pack_blocked_even_if_cached_locally(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    blob = b"unlicensed-checkpoint"
    pack_id = "unlicensed_gfarm"
    _seed_cache(cache_root, pack_id, "ppo_019.pt", blob)
    raw = _make_manifest([
        _make_pack(
            pack_id,
            [_file_entry("ppo_019.pt", blob)],
            auto_download_default=False,
            code_license="NONE",
        ),
    ])

    with store.connect() as db:
        status = mc.inspect_community_packs(store, db, raw)[pack_id]
        assert status["status"] == "unlicensed_blocked"
        assert status["auto_download"] is False
        assert status["installable"] is False
        assert status["installed"] is False
        assert status["download_bytes"] == 0

        with pytest.raises(catalog.ModelError, match="未声明许可证"):
            mc.install_community_pack(store, db, raw, pack_id)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}


def test_online_https_download_rejects_untrusted_host_and_verifies_sha256(tmp_path, monkeypatch):
    dest = tmp_path / "dl.bin"

    # 拒绝 http://、非白名单域名、非 443 端口、凭据与控制字符
    for bad_url in (
        "http://github.com/org/repo/releases/download/v1/a.bin",
        "https://evil.example.com/a.bin",
        "https://github.com:8443/org/repo/a.bin",
        "https://user:pass@github.com/org/repo/a.bin",
        "https://github.com/org/repo/a\n.bin",
    ):
        with pytest.raises(catalog.ModelError):
            catalog.download_community(bad_url, dest, 1024, lambda n: None)
        assert not dest.exists()

    # 重定向校验：放行白名单 HTTPS，拒绝非白名单或 HTTP
    handler = catalog._CommunityRedirect()
    req = urllib.request.Request("https://github.com/org/repo/a.bin")
    for ok_target in (
        "https://objects.githubusercontent.com/bucket/obj",
        "https://release-assets.githubusercontent.com/bucket/obj",
        "https://www.modelscope.cn/models/a/b/resolve/master/shop_faces.onnx",
    ):
        redirected = handler.redirect_request(req, None, 302, "Found", {}, ok_target)
        assert redirected is not None and redirected.full_url == ok_target

    for bad_target in (
        "https://evil.example.com/payload.bin",
        "http://objects.githubusercontent.com/bucket/obj",
    ):
        with pytest.raises(catalog.ModelError):
            handler.redirect_request(req, None, 302, "Found", {}, bad_target)

    # 放行 www.modelscope.cn 与 github.com 正常下载
    payload = b"valid-online-bytes"
    seen_handlers = []

    class _FakeOpener:
        def open(self, request, timeout=35):
            return io.BytesIO(payload)

    def _fake_build_opener(*handlers):
        seen_handlers.extend(handlers)
        return _FakeOpener()

    monkeypatch.setattr(catalog, "build_opener", _fake_build_opener)
    for ok_url in (
        "https://www.modelscope.cn/models/a/b/resolve/master/a.onnx",
        "https://github.com/org/repo/releases/download/v1/a.bin",
    ):
        catalog.download_community(ok_url, dest, 1024, lambda n: None)
        assert dest.read_bytes() == payload
        dest.unlink()
    assert catalog._CommunityRedirect in seen_handlers

    # 在线下载返回错误 SHA-256 内容时必须拒绝且 objects/ 与 SQLite 零残留
    store = ModelLibrary(tmp_path / "app")
    pack_id = "online_pack"
    raw = _make_manifest([_make_pack(pack_id, [_file_entry("weights.pt", payload)])])

    def _bad_download(url, target, limit, report):
        target.write_bytes(b"corrupted-download")

    monkeypatch.setattr(catalog, "download_community", _bad_download)
    with store.connect() as db:
        with pytest.raises(catalog.ModelError):
            mc.install_community_pack(store, db, raw, pack_id)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}
        assert not (store.home / "community" / pack_id).exists()

    # 正常哈希通过
    def _good_download(url, target, limit, report):
        target.write_bytes(payload)
        report(len(payload))

    monkeypatch.setattr(catalog, "download_community", _good_download)
    with store.connect() as db:
        mc.install_community_pack(store, db, raw, pack_id)
        assert (store.objects / _sha256(payload)).read_bytes() == payload
        assert pack_id in mc.list_community_installs(db)


def test_onnx_vision_pack_runs_cpu_session_check_on_install_and_verify(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    good_onnx = _tiny_identity_onnx()
    pack_ok = "mini_onnx_ok"
    _seed_cache(cache_root, pack_ok, "model/classify/tiny.onnx", good_onnx)
    raw_ok = _make_manifest([
        _make_pack(
            pack_ok,
            [_file_entry(
                "model/classify/tiny.onnx",
                good_onnx,
                url="https://www.modelscope.cn/models/a/b/resolve/master/tiny.onnx",
            )],
            mode="onnx_maa_classify",
        ),
    ])

    with store.connect() as db:
        mc.install_community_pack(store, db, raw_ok, pack_ok)
        info = mc.list_community_installs(db)[pack_ok]["body"]
        assert info["onnx"]
        assert info["onnx"][0]["inputs"][0]["shape"] == [1, 2]
        assert info["onnx"][0]["outputs"][0]["shape"] == [1, 2]
        vmsg = mc.verify_community_pack(store, db, raw_ok, pack_ok)
        assert "校验通过" in vmsg

    # 坏 ONNX 字节（即便与清单 SHA-256 一致）也必须被 onnxruntime CPU 会话拒绝，且 objects/ 零残留
    store_bad = ModelLibrary(tmp_path / "app_bad")
    bad_onnx = b"not-a-valid-onnx-protobuf"
    pack_bad = "mini_onnx_bad"
    _seed_cache(cache_root, pack_bad, "model/classify/bad.onnx", bad_onnx)
    raw_bad = _make_manifest([
        _make_pack(
            pack_bad,
            [_file_entry(
                "model/classify/bad.onnx",
                bad_onnx,
                url="https://www.modelscope.cn/models/a/b/resolve/master/bad.onnx",
            )],
            mode="onnx_maa_classify",
        ),
    ])

    with store_bad.connect() as db:
        with pytest.raises(catalog.ModelError, match="ONNX"):
            mc.install_community_pack(store_bad, db, raw_bad, pack_bad)
        assert list(store_bad.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}
        assert not (store_bad.home / "community" / pack_bad).exists()


def test_install_rejects_actual_total_size_over_max_model_without_polluting_objects(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setattr(catalog, "MAX_MODEL", 50)

    blob_1 = b"A" * 30
    blob_2 = b"B" * 30
    pack_id = "oversize_actual_pack"
    _seed_cache(cache_root, pack_id, "part1.bin", blob_1)
    _seed_cache(cache_root, pack_id, "part2.bin", blob_2)
    # 清单声明估算值仅 10 字节（低于 50 字节阈值），但实际暂存总字节为 60 字节（超限）。
    raw = _make_manifest([
        _make_pack(pack_id, [
            {"local_relpath": "part1.bin", "size_bytes": 5, "sha256": _sha256(blob_1),
             "url": "https://github.com/author/project/releases/download/v1.0.0/part1.bin"},
            {"local_relpath": "part2.bin", "size_bytes": 5, "sha256": _sha256(blob_2),
             "url": "https://github.com/author/project/releases/download/v1.0.0/part2.bin"},
        ]),
    ])

    with store.connect() as db:
        with pytest.raises(catalog.ModelError, match="实际总大小超出上限"):
            mc.install_community_pack(store, db, raw, pack_id)
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}
        assert not (store.home / "community" / pack_id).exists()


def test_install_rejects_regular_file_target_without_rmtree_error(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    store = ModelLibrary(tmp_path / "app")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(catalog, "download_community", lambda *a, **kw: pytest.fail("unexpected network"))

    blob = b"safe-weights-payload"
    pack_id = "file_collision_pack"
    _seed_cache(cache_root, pack_id, "model.pt", blob)
    raw = _make_manifest([_make_pack(pack_id, [_file_entry("model.pt", blob)])])

    stray = store.home / "community" / pack_id
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"preexisting-regular-file")

    with store.connect() as db:
        with pytest.raises(catalog.ModelError, match="不是目录"):
            mc.install_community_pack(store, db, raw, pack_id)
        assert stray.is_file() and stray.read_bytes() == b"preexisting-regular-file"
        assert list(store.objects.iterdir()) == []
        assert mc.list_community_installs(db) == {}

    # 额外直接验证安全清理助手对普通文件与目录均不抛 NotADirectoryError。
    mc._remove_path(stray)
    assert not stray.exists()
    temp_dir = store.home / "community" / "temp_dir_cleanup"
    temp_dir.mkdir(parents=True, exist_ok=True)
    (temp_dir / "nested.bin").write_bytes(b"x")
    mc._remove_path(temp_dir)
    assert not temp_dir.exists()

