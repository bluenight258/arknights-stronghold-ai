"""实机状态目录、跨进程互斥和热控制文件的原子写入。"""
from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_PROJECT = Path(__file__).resolve().parents[1]


def debug_dir(root: Path = _PROJECT) -> Path:
    # 仅重定向默认工程，测试显式传入的沙盒根目录仍然独立。
    test_root = os.environ.get("STRONGHOLD_TEST_RUNTIME")
    if test_root and root.resolve() == _PROJECT:
        return Path(test_root) / "debug"
    return root / "debug"


class LockBusy(TimeoutError):
    """另一个进程仍持有锁。"""


@contextmanager
def file_lock(path: Path, timeout: float = 2.0) -> Iterator[None]:
    """锁定独立文件，避免 os.replace 更换被锁定文件。进程退出即自动释放。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)

            def acquire():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        deadline = time.monotonic() + timeout
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise LockBusy(f"无法取得文件锁 {path.name}") from exc
                time.sleep(0.015)
        # 关闭句柄同时解锁。锁文件不能删除，否则另一个进程可能锁到新文件。
        yield


def live_task_running(directory: Path) -> bool:
    """保护已启动任务的记忆和日志，真正的互斥仍由启动器全程持锁。"""
    path = directory / "run_live.lock"
    if not path.exists():
        return False
    try:
        with file_lock(path, timeout=0):
            return False
    except OSError:
        return True


def control_lock(path: Path):
    return file_lock(path.with_suffix(".lock"))


def write_control(path: Path, state: dict) -> None:
    """调用者负责在整个读改写操作期间持锁，写入失败必须向上传播。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="control-", suffix=".part",
                                     delete=False, mode="w", encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(state, stream, ensure_ascii=False, indent=2)
        except Exception:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(3):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02)
    finally:
        tmp.unlink(missing_ok=True)
