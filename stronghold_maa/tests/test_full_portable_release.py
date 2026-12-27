"""The group package is built from published files, never an existing installation."""
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import build_full_portable as bundle


VERSION = bundle.MAA.joinpath("VERSION").read_text("ascii").strip()


def fixture_zip(extra=""):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        top = f"StrongholdAI-V{VERSION}-OnDemand-Portable/"
        for name in ("runtime/python/python.exe", "stronghold_maa/models.on-demand", "离线自检.bat",
                     "启动桌面端控制台.bat", "使用说明.md", "stronghold_maa/VERSION"):
            archive.writestr(top + name, VERSION if name.endswith("VERSION") else b"")
        if extra:
            archive.writestr(top + extra, b"unexpected")
    return buffer.getvalue()


@pytest.mark.parametrize("extra", [
    "stronghold_maa/models/secret.onnx", "stronghold_maa/Model_Library/models.sqlite3",
    "stronghold_maa/debug/log.txt", "../escape.txt", "C:/escape", "x\\..\\escape",
    "stronghold_maa/version",
])
def test_reject_local_or_unsafe_archive(extra):
    with zipfile.ZipFile(io.BytesIO(fixture_zip(extra))) as archive, pytest.raises(ValueError):
        bundle.check_program(archive, VERSION)


def test_version_and_instructions():
    with zipfile.ZipFile(io.BytesIO(fixture_zip())) as archive:
        assert len(bundle.check_program(archive, VERSION)) == 6
        with pytest.raises(ValueError):
            bundle.check_program(archive, "0.0.0")
    doc = {"models": {"unified_metav3": {"name": "MetaV3", "adapter": "alphaark"}}}
    text = bundle.guide(VERSION, doc)
    assert "1 个模型包、2 个可选配置" in text and "无需联网" in text and "离线自检.bat" in text


def test_refuse_untrusted_inputs_before_model_loading(tmp_path):
    program = tmp_path / "portable.zip"
    program.write_bytes(fixture_zip())
    sums = program.with_suffix(".zip.sha256")
    out = tmp_path / "out"
    sums.write_text("0" * 64 + "  portable.zip", encoding="utf8")
    with pytest.raises(ValueError, match="便携包校验失败"):
        bundle.build(program, tmp_path, tmp_path, out)
    sums.write_text(hashlib.sha256(program.read_bytes()).hexdigest() + "  portable.zip", encoding="utf8")
    (tmp_path / "catalog.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="公开目录"):
        bundle.build(program, tmp_path, tmp_path, out)
    assert not out.exists()
