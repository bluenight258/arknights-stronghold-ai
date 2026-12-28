"""E2E 测试基础设施与外部边界适配器（CLI 进程驱动、HTTP 客户端、隔离工作目录、设备边界夹具、只读基线校验）。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
import requests

E2E_DIR = Path(__file__).resolve().parent
MAA_ROOT = E2E_DIR.parent.parent
WORKSPACE_ROOT = MAA_ROOT.parent
RL_DIR = WORKSPACE_ROOT / "stronghold_rl_ai"
RL_DATA_DIR = RL_DIR / "data"
MODELS_DIR = MAA_ROOT / "models"

READONLY_REFERENCE_DIRS: tuple[str, ...] = (
    "third_party/StrongholdAssistant",
    "third_party/MAA-AutoPick-Release",
)
READONLY_RL_DATA_DIR = "stronghold_rl_ai/data"


def write_png_file(path: Path, image: np.ndarray) -> None:
    """使用 cv2.imencode + Path.write_bytes 安全写入含中文路径的 PNG 图像（规避 Windows cv2.imwrite ASCII 限制）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {path}")
    path.write_bytes(buf.tobytes())


def ensure_maa_import_paths() -> None:
    """将 stronghold_maa 与 stronghold_rl_ai 加入模块检索路径（仅用于按需公开入口调用）。"""
    for p in (str(MAA_ROOT), str(RL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def find_free_port(host: str = "127.0.0.1") -> int:
    """申请一个当前未被占用的本地 TCP 端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def is_port_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    """检测指定端口是否处于监听状态。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, int(port))) == 0


def wait_port_closed(port: int, host: str = "127.0.0.1", timeout_sec: float = 4.0) -> bool:
    """等待端口确定性释放，防止端口泄漏未被检出。"""
    deadline = time.monotonic() + max(0.2, timeout_sec)
    while time.monotonic() < deadline:
        if not is_port_listening(port, host=host, timeout=0.15):
            return True
        time.sleep(0.08)
    return not is_port_listening(port, host=host, timeout=0.15)


def _is_junction_path(p: Path) -> bool:
    """判断路径是否为 Windows Directory Junction（兼容不同 Python 小版本）。"""
    fn = getattr(os.path, "isjunction", None)
    if callable(fn):
        try:
            if fn(str(p)):
                return True
        except OSError:
            pass
    p_fn = getattr(p, "is_junction", None)
    if callable(p_fn):
        try:
            if p_fn():
                return True
        except OSError:
            pass
    return False


def unlink_junctions_in_root(root: Path) -> None:
    """安全卸载目录树内全部 Windows Directory Junction，绝不穿透进入目标目录，绝不使用 Path.rglob('*')。"""
    if not root.exists() and not _is_junction_path(root):
        return
    if _is_junction_path(root):
        try:
            root.rmdir()
        except OSError:
            pass
        return
    if not root.is_dir():
        return
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            ep = Path(entry.path)
            if _is_junction_path(ep):
                try:
                    ep.rmdir()
                except OSError:
                    pass
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(ep)
            except OSError:
                pass


def safe_rmtree_preserving_junction_targets(root: Path) -> None:
    """先卸载全部 Junction 再递归删除目录，确保绝不误删 Junction 指向的目标文件。"""
    if not root.exists() and not _is_junction_path(root):
        return
    unlink_junctions_in_root(root)
    if _is_junction_path(root):
        try:
            root.rmdir()
        except OSError:
            pass
        return
    if root.is_file() or root.is_symlink():
        root.unlink(missing_ok=True)
        return
    if root.exists():
        shutil.rmtree(root, ignore_errors=False)


@contextmanager
def preserve_stronghold_debug_dir(debug_dir: Path) -> Iterator[None]:
    """在执行可能写入 debug_dir 的操作前备份（排除 maafw.log/__pycache__/.pytest_cache），并在 finally 无条件还原。"""
    if os.environ.get("STRONGHOLD_TEST_RUNTIME") and debug_dir.resolve() == (MAA_ROOT / "debug").resolve():
        # 已重定向到独立目录，不能用测试开始时的备份覆盖正在运行的实机。
        yield
        return
    ignored_dirs = {"__pycache__", ".pytest_cache"}
    backup_files: dict[Path, bytes] = {}
    existed_before: set[Path] = set()
    existed_dirs_before: set[Path] = set()
    if debug_dir.is_dir():
        for root, dirs, files in os.walk(debug_dir, followlinks=False):
            dirs[:] = [d for d in dirs if d not in ignored_dirs and not _is_junction_path(Path(root) / d)]
            for d in dirs:
                existed_dirs_before.add(Path(root) / d)
            for fn in files:
                if fn == "maafw.log":
                    continue
                fp = Path(root) / fn
                if fp.is_file():
                    existed_before.add(fp)
                    backup_files[fp] = fp.read_bytes()
    try:
        yield
    finally:
        if debug_dir.is_dir():
            for root, dirs, files in os.walk(debug_dir, topdown=False, followlinks=False):
                cur_root = Path(root)
                if any(part in ignored_dirs for part in cur_root.relative_to(debug_dir).parts):
                    continue
                for fn in files:
                    if fn == "maafw.log":
                        continue
                    fp = cur_root / fn
                    if fp.is_file() and fp not in existed_before:
                        fp.unlink(missing_ok=True)
                for d in dirs:
                    if d in ignored_dirs:
                        continue
                    dp = cur_root / d
                    if _is_junction_path(dp):
                        continue
                    if dp not in existed_dirs_before and dp.is_dir():
                        try:
                            dp.rmdir()
                        except OSError:
                            pass
            for orig_fp, content in backup_files.items():
                orig_fp.parent.mkdir(parents=True, exist_ok=True)
                orig_fp.write_bytes(content)


def _create_dir_junction_or_copy(src: Path, dst: Path) -> None:
    """在 Windows 上优先创建目录联接（零磁盘占用、零子进程开销），失败时退回拷贝。"""
    if dst.exists():
        return
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(src), str(dst))
            if dst.exists():
                return
        except OSError:
            # CreateJunction 在无权限时可能先创建空目录再失败。
            # 只移除这次尝试产生的空目录，禁止向已有联接复制。
            if dst.exists():
                if _is_junction_path(dst) or dst.is_symlink():
                    raise
                dst.rmdir()
    ignore = shutil.ignore_patterns("*_backup_*", "staging_*") if src == MODELS_DIR else None
    shutil.copytree(src, dst, ignore=ignore)


def link_installed_runners(root: Path) -> None:
    """Keep existing native engines at their verified path, never link the writable store."""
    ensure_maa_import_paths()
    from agent.model_catalog import RUNNERS

    for key in RUNNERS:
        source = MODELS_DIR / key
        if not (source / "manifest.json").is_file():
            continue
        target = root / "models" / key
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(source), str(target))
        else:
            target.symlink_to(source, target_is_directory=True)


def register_test_policy(root: Path, slug: str = "e2e") -> Path:
    """Use a real V8-compatible graph without requiring a distributed checkpoint."""
    from tempfile import TemporaryDirectory

    ensure_maa_import_paths()
    from agent.model_library import ModelLibrary
    from policy_fixture import policy_bytes

    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "policy.onnx"
        path.write_bytes(policy_bytes())
        ModelLibrary(root).import_onnx(path, slug, "1")
    return root / "models" / f"local_{slug}.onnx"


def create_isolated_root(
    tmp_path: Path,
    *,
    models_mode: str = "junction",  # "junction" | "empty" | "corrupt" | "subset"
    subset_models: tuple[str, ...] = (),
    corrupt_filename: str = "corrupt_zero.onnx",
    corrupt_bytes: bytes = b"",
) -> Path:
    """
    在 tmp_path 下构建完全隔离的运行根目录：
      - debug/ 独立可写且初始为空，绝不污染仓库 stronghold_maa/debug/；
      - ui/ 独立拷贝，确保静态 HTML 读取一致；
      - agent/、resource/、scripts/ 通过只读联接复用，根脚本按需拷贝；
      - models/ 支持完整复用、空目录、损坏模型与子集目录四种边界形态。
    """
    root = tmp_path / "isolated_maa"
    root.mkdir(parents=True, exist_ok=True)
    (root / "debug").mkdir(parents=True, exist_ok=True)

    # 拷贝 ui/
    if (MAA_ROOT / "ui").is_dir():
        shutil.copytree(MAA_ROOT / "ui", root / "ui", dirs_exist_ok=True)

    # 拷贝根目录入口文件
    for fname in ("VERSION", "web_ui.py", "run_live.py", "desktop_app.py", "interface.json", "README.md", "requirements.txt"):
        src_f = MAA_ROOT / fname
        if src_f.is_file():
            shutil.copy2(src_f, root / fname)

    # 联接只读子树
    for dname in ("agent", "resource", "scripts", "config", "data"):
        src_d = RL_DATA_DIR if dname == "data" else MAA_ROOT / dname
        if src_d.is_dir():
            _create_dir_junction_or_copy(src_d, root / dname)

    # 配置 models/
    models_dst = root / "models"
    if models_mode == "junction":
        if MODELS_DIR.is_dir():
            _create_dir_junction_or_copy(MODELS_DIR, models_dst)
        else:
            models_dst.mkdir(parents=True, exist_ok=True)
    elif models_mode == "empty":
        models_dst.mkdir(parents=True, exist_ok=True)
    elif models_mode == "corrupt":
        models_dst.mkdir(parents=True, exist_ok=True)
        (models_dst / corrupt_filename).write_bytes(corrupt_bytes)
    elif models_mode == "subset":
        models_dst.mkdir(parents=True, exist_ok=True)
        for mname in subset_models:
            src_m = MODELS_DIR / mname
            if src_m.is_file():
                dst_m = models_dst / mname
                try:
                    os.link(src_m, dst_m)
                except OSError:
                    shutil.copy2(src_m, dst_m)
    else:
        raise ValueError(f"未知 models_mode: {models_mode}")

    return root


def _build_no_torch_blocker(blocker_dir: Path) -> Path:
    """在临时目录生成阻断 torch 导入的 sitecustomize，验证零 PyTorch 兼容性。"""
    blocker_dir.mkdir(parents=True, exist_ok=True)
    (blocker_dir / "sitecustomize.py").write_text(
        "import sys\n"
        "class _BlockTorchFinder:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'torch' (blocked by E2E no-torch env)\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorchFinder())\n",
        encoding="utf-8",
    )
    return blocker_dir


def run_cli_subprocess(
    script_path: Path,
    args: list[str] | tuple[str, ...] = (),
    *,
    cwd: Path | None = None,
    env_extra: dict[str, str] | None = None,
    block_torch: bool = True,
    tmp_blocker_dir: Path | None = None,
    timeout: float = 20.0,
) -> subprocess.CompletedProcess[str]:
    """以独立子进程执行 Python CLI 入口，支持无 PyTorch 环境与无头 Qt 环境变量注入。"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    if cwd and cwd.resolve() != MAA_ROOT.resolve() and (cwd / "desktop_app.py").is_file():
        # 桌面端使用本用例自己的隔离目录，保证重启前后读到同一份手动覆盖。
        env.pop("STRONGHOLD_TEST_RUNTIME", None)

    pp_parts: list[str] = []
    if block_torch and tmp_blocker_dir is not None:
        _build_no_torch_blocker(tmp_blocker_dir)
        pp_parts.append(str(tmp_blocker_dir))
    pp_parts.extend([str(cwd or MAA_ROOT), str(RL_DIR)])
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    if env_extra:
        env.update(env_extra)

    cmd = [sys.executable, "-X", "utf8", str(script_path), *list(args)]
    return subprocess.run(
        cmd,
        cwd=str(cwd or MAA_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def run_pytest_subprocess(
    test_path: Path,
    *,
    cwd: Path | None = None,
    extra_args: list[str] | tuple[str, ...] = ("-q",),
    timeout: float = 90.0,
    basetemp: Path | None = None,
    cache_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """以独立子进程执行 python -m pytest，防止纯 pytest 函数风格文件用直跑脚本静默退出 0 假通过。"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    pp_parts: list[str] = [str(cwd or MAA_ROOT), str(RL_DIR)]
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    cmd = [sys.executable, "-X", "utf8", "-m", "pytest", str(test_path), *list(extra_args)]
    if basetemp is not None:
        cmd.append(f"--basetemp={basetemp}")
    if cache_dir is not None:
        cmd.extend(["-o", f"cache_dir={cache_dir}"])
    return subprocess.run(
        cmd,
        cwd=str(cwd or MAA_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def snapshot_tree_hashes(base_dir: Path, *, ignore_names: tuple[str, ...] = ("__pycache__", ".pytest_cache")) -> dict[str, tuple[int, str]]:
    """采样目录中全部文件的 (size, sha256) 基线快照，用于校验只读目录零篡改。"""
    result: dict[str, tuple[int, str]] = {}
    if not base_dir.is_dir():
        return result
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in ignore_names]
        for fn in sorted(files):
            if fn in ignore_names:
                continue
            fp = Path(root) / fn
            rel = fp.relative_to(base_dir).as_posix()
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            result[rel] = (int(fp.stat().st_size), h.hexdigest())
    return result


def diff_tree_snapshots(
    before: dict[str, tuple[int, str]],
    after: dict[str, tuple[int, str]],
) -> dict[str, list[str]]:
    """对比前后两次目录树快照，返回新增/删除/修改清单。"""
    before_keys = set(before.keys())
    after_keys = set(after.keys())
    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before[k] != after[k])
    return {"added": added, "removed": removed, "modified": modified}


class HttpApiClient:
    """基于 requests 的本地 HTTP REST 客户端封装（用于不透明盒 API 测试）。"""

    def __init__(self, base_url: str, timeout: float = 8.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def get(self, path: str, **kwargs: Any) -> requests.Response:
        return self.session.get(f"{self.base_url}{path}", timeout=kwargs.pop("timeout", self.timeout), **kwargs)

    def post(self, path: str, json_body: Any = None, **kwargs: Any) -> requests.Response:
        return self.session.post(
            f"{self.base_url}{path}",
            json=json_body,
            timeout=kwargs.pop("timeout", self.timeout),
            **kwargs,
        )

    def post_raw(self, path: str, raw_body: bytes, content_type: str = "application/json") -> requests.Response:
        return self.session.post(
            f"{self.base_url}{path}",
            data=raw_body,
            headers={"Content-Type": content_type},
            timeout=self.timeout,
        )

    def close(self) -> None:
        self.session.close()


class FakeDeviceJob:
    """模拟 MaaController 异步 Job 返回对象。"""

    def __init__(self, result: Any = True):
        self._result = result

    def wait(self) -> FakeDeviceJob:
        return self

    def get(self) -> Any:
        return self._result


@dataclass
class FakeScreenDevice:
    """
    外设边界模拟器（仅模拟 MaaController 屏幕抓取与输入事件边界，不介入任何业务逻辑）：
      - 支持多帧序列或点击回调切换画面（如点击干员/商店卡后弹出详情栏）；
      - 完整记录 clicks / swipes / touch_downs / touch_moves / touch_ups / keys。
    """

    current_image: np.ndarray
    on_click_cb: Callable[[int, int, FakeScreenDevice], None] | None = None
    on_swipe_cb: Callable[[int, int, int, int, FakeScreenDevice], None] | None = None
    frame_queue: list[np.ndarray] = field(default_factory=list)
    clicks: list[tuple[int, int]] = field(default_factory=list)
    swipes: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    touch_downs: list[tuple[int, int]] = field(default_factory=list)
    touch_moves: list[tuple[int, int]] = field(default_factory=list)
    touch_ups: int = 0
    keys_down: list[int] = field(default_factory=list)
    keys_up: list[int] = field(default_factory=list)
    keys_clicked: list[int] = field(default_factory=list)

    def post_screencap(self) -> FakeDeviceJob:
        if self.frame_queue:
            self.current_image = self.frame_queue.pop(0)
        return FakeDeviceJob(self.current_image)

    def post_click(self, x: int, y: int) -> FakeDeviceJob:
        self.clicks.append((int(x), int(y)))
        if self.on_click_cb is not None:
            self.on_click_cb(int(x), int(y), self)
        return FakeDeviceJob(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int = 300) -> FakeDeviceJob:
        self.swipes.append((int(x1), int(y1), int(x2), int(y2), int(dur)))
        if self.on_swipe_cb is not None:
            self.on_swipe_cb(int(x1), int(y1), int(x2), int(y2), self)
        return FakeDeviceJob(True)

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> FakeDeviceJob:
        self.touch_downs.append((int(x), int(y)))
        return FakeDeviceJob(True)

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> FakeDeviceJob:
        self.touch_moves.append((int(x), int(y)))
        return FakeDeviceJob(True)

    def post_touch_up(self, contact: int = 0) -> FakeDeviceJob:
        self.touch_ups += 1
        return FakeDeviceJob(True)

    def post_key_down(self, vk: int) -> FakeDeviceJob:
        self.keys_down.append(int(vk))
        return FakeDeviceJob(True)

    def post_key_up(self, vk: int) -> FakeDeviceJob:
        self.keys_up.append(int(vk))
        return FakeDeviceJob(True)

    def post_click_key(self, vk: int) -> FakeDeviceJob:
        self.keys_clicked.append(int(vk))
        return FakeDeviceJob(True)


def run_concurrent_memory_rw(
    client_factory: Callable[[], HttpApiClient],
    *,
    writer_rounds: int = 12,
    reader_rounds: int = 24,
) -> tuple[list[dict[str, Any]], list[str]]:
    """并发向 /api/ai-memory 写入并通过 /api/status + /api/ai-memory 读取，校验无截断损坏 JSON。"""
    errors: list[str] = []
    snapshots: list[dict[str, Any]] = []
    lock = threading.Lock()

    def _writer() -> None:
        cli = client_factory()
        try:
            for idx in range(writer_rounds):
                resp = cli.post(
                    "/api/ai-memory",
                    {"patch": {"ocr": {"round": 1 + (idx % 15), "money": 5 + idx}}},
                )
                if resp.status_code != 200:
                    with lock:
                        errors.append(f"writer HTTP {resp.status_code}: {resp.text[:160]}")
                else:
                    try:
                        data = resp.json()
                        if not data.get("ok"):
                            with lock:
                                errors.append(f"writer not ok: {data}")
                    except Exception as exc:
                        with lock:
                            errors.append(f"writer invalid json: {exc}")
        finally:
            cli.close()

    def _reader() -> None:
        cli = client_factory()
        try:
            for _ in range(reader_rounds):
                for ep in ("/api/ai-memory", "/api/status?since=0"):
                    resp = cli.get(ep)
                    if resp.status_code != 200:
                        with lock:
                            errors.append(f"reader {ep} HTTP {resp.status_code}")
                        continue
                    try:
                        parsed = json.loads(resp.text)
                        if isinstance(parsed, dict):
                            with lock:
                                snapshots.append(parsed)
                    except Exception as exc:
                        with lock:
                            errors.append(f"reader {ep} corrupted json: {exc}")
        finally:
            cli.close()

    threads = [
        threading.Thread(target=_writer),
        threading.Thread(target=_writer),
        threading.Thread(target=_reader),
        threading.Thread(target=_reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)
    return snapshots, errors
