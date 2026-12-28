"""默认控制器和桌面端子进程均使用每个用例独立的状态目录。"""
import pytest


@pytest.fixture(autouse=True)
def isolate_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STRONGHOLD_TEST_RUNTIME", str(tmp_path / "runtime"))
    # 独立桌面进程可以重定向自己的运行目录，但不能从离屏 Qt 测试启动真实模拟器工具。
    monkeypatch.setenv("STRONGHOLD_TEST_NO_DEVICES", "1")
    # Only the dedicated fake-feed tests opt into the automatic background check.
    monkeypatch.setenv("STRONGHOLD_OFFLINE", "1")
