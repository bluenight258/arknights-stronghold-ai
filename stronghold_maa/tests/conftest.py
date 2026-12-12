"""默认控制器和桌面端子进程均使用每个用例独立的状态目录。"""
import pytest


@pytest.fixture(autouse=True)
def isolate_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STRONGHOLD_TEST_RUNTIME", str(tmp_path / "runtime"))
