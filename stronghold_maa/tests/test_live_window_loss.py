"""Exercise run_task with a fake Win32 window, Maa job and packet bridge."""
import ctypes
from ctypes import wintypes
import io
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import run_live as live
from agent import alphaark_community, model_router, packet_capture, packet_fast


class WindowLossTests(unittest.TestCase):
    def simulate(self, owners, *, mode="auto", kind="win32", succeeded=True, stop=False,
                 done_at=12, interrupt=False, restart=False, stopping=False):
        # 0 means destroyed. None means that Windows couldn't confirm the PID.
        hwnd = ctypes.c_void_p(0x100000020)
        windows = [NS(hwnd=hwnd), NS(hwnd=99)]
        owners = list(owners)
        user32 = Mock()

        def exists(handle):
            self.assertEqual(getattr(handle, "value", handle), hwnd.value)
            self.owner = owners.pop(0) if len(owners) > 1 else owners[0]
            if isinstance(self.owner, Exception):
                raise self.owner
            return self.owner != 0

        def owner(handle, out):
            if self.owner is None:
                return 0
            ctypes.cast(out, ctypes.POINTER(wintypes.DWORD)).contents.value = self.owner
            return 123

        user32.IsWindow.side_effect = exists
        user32.GetWindowThreadProcessId.side_effect = owner
        self.probe = user32.IsWindow
        self.ticks = 0

        def delay(seconds):
            if interrupt:
                raise KeyboardInterrupt
            self.ticks += 1
            self.assertLess(self.ticks, 20, "task did not stop after window loss")

        core = Mock(loop_stop_requested=stop, _mcp_bridge=None)
        core._stall_reason = "stalled" if restart else None
        core.read_manual_control.return_value = {"auto_restart_on_stall": True}
        core._get_brain.return_value.avoid_covenants = set()
        ctrl = Mock()
        ctrl.post_screencap.return_value.wait.return_value.succeeded = False
        self.tasker = Mock(inited=True, stopping=stopping)
        self.tasker.post_task.return_value = NS(
            job_id=1, done=lambda: self.ticks >= done_at, succeeded=succeeded,
        )
        self.bridge = Mock()
        buf = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(buf))
            stack.enter_context(patch.dict(sys.modules, {"maa.tasker": NS(Tasker=lambda: self.tasker)}))
            stack.enter_context(patch.object(ctypes, "windll", NS(user32=user32), create=True))
            stack.enter_context(patch.multiple(
                live, sys=NS(platform="win32"), _CLEANUP_EXIT_REGISTERED=True,
                time=NS(sleep=delay, monotonic=lambda: self.ticks * .05),
                cleanup_debug_cache=lambda: {"freed_mb": 0.0}, StrongholdAgentController=lambda: core,
                _discover_targets=lambda: (windows, []), _connect_target=lambda *a, **kw: (kind, ctrl, 0),
                _pc_input_blocked=lambda *a: False, _register_local_resource=Mock(),
                _build_auto_override=Mock(return_value={}), _build_check_override=Mock(return_value={}),
            ))
            stack.enter_context(patch.object(model_router, "resolve_opening", return_value=("", "band_bonus")))
            stack.enter_context(patch.object(alphaark_community, "community_native_status", return_value={}))
            stack.enter_context(patch.object(packet_capture, "create_packet_source"))
            stack.enter_context(patch.object(packet_fast, "BackgroundPacketBridge", return_value=self.bridge))
            code = live.run_task.__wrapped__(
                mode, model_path="alphaark_v040", perception_mode="packet_fast" if mode == "auto" else "ocr",
            )
        self.output = buf.getvalue()
        if mode == "auto":
            self.bridge.close.assert_called_once_with()
            self.assertIsNone(core._packet_bridge)
        return code

    def test_window_destroyed_or_reused(self):
        for owners in ([701, 0], [701, 702], [701, None, 0]):
            with self.subTest(owners=owners):
                self.assertEqual(self.simulate(owners, succeeded=False), 6)
                self.tasker.post_stop.assert_called_once_with()
                self.tasker.post_stop.return_value.wait.assert_not_called()
                self.assertIn("游戏窗口", self.output)
                self.assertNotIn("请查看框架日志", self.output)
                self.assertLess(self.ticks, 12)

    def test_window_already_destroyed_at_connection(self):
        self.assertEqual(self.simulate([0], mode="single"), 6)
        self.tasker.post_task.assert_not_called()
        self.tasker.post_stop.assert_not_called()

    def test_job_finishes_during_window_query(self):
        job = NS(done=False)
        tasker = Mock(stopping=False)

        def query(hwnd):
            job.done = True
            return 0

        with patch.object(live, "_window_pid", side_effect=query):
            live._check_window(42, 701, tasker, NS(loop_stop_requested=False), job)
        self.assertTrue(job.done)
        tasker.post_stop.assert_not_called()

    def test_advisor_does_not_resubmit_after_loss(self):
        for done_at in (0, 12):
            with self.subTest(done_at=done_at):
                self.assertEqual(self.simulate([701, 0], mode="advisor", done_at=done_at), 6)
                self.tasker.post_task.assert_called_once()

    def test_valid_or_unknown_window_is_not_loss(self):
        for owners in ([701], [701, None], [None, 701], [701, OSError()], [701, ctypes.ArgumentError()]):
            with self.subTest(owners=owners):
                self.assertEqual(self.simulate(owners), 0)
                self.assertGreaterEqual(self.probe.call_count, 2)
                self.tasker.post_stop.assert_not_called()

    def test_adb_does_not_watch_pc_windows(self):
        self.assertEqual(self.simulate([0], kind="adb-native"), 0)
        self.probe.assert_not_called()

    def test_completed_job_and_requested_stop_keep_original_result(self):
        self.assertEqual(self.simulate([701, 0], done_at=0), 0)
        self.tasker.post_stop.assert_not_called()
        self.assertEqual(self.simulate([701, 0], stop=True, succeeded=False), 0)
        self.tasker.post_stop.assert_not_called()
        self.assertEqual(self.simulate([701, 0], stopping=True, succeeded=False), 6)
        self.tasker.post_stop.assert_not_called()
        self.assertIn("请查看框架日志", self.output)

    def test_restart_and_ctrl_c_are_preserved(self):
        self.assertEqual(self.simulate([701, 0], restart=True), live.EXIT_CODE_AUTO_RESTART)
        self.tasker.post_stop.assert_called_once_with()
        self.tasker.post_stop.return_value.wait.assert_not_called()
        self.assertEqual(self.simulate([701], interrupt=True), 0)
        self.tasker.post_stop.return_value.wait.assert_called_once_with()

    def test_old_and_invalid_job_handles(self):
        job = NS(job_id=0, wait=Mock())
        self.assertIsNone(live._wait_task_interruptibly(job))
        job.wait.assert_not_called()
        job.job_id = 1
        self.assertIsNone(live._wait_task_interruptibly(job))
        job.wait.assert_called_once_with()
