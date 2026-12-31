"""Single-reader hand advice for hybrid automatic play. Never run input here."""
from __future__ import annotations

import logging
import threading


class ParallelAdvice:
    """At most one running job and one replacement. Only the packet thread publishes."""

    def __init__(self):
        self._cv = threading.Condition()
        self._thread = None
        self._closed = False
        self._revision = 0
        self._pending = None
        self._done = None

    def submit(self, key, work):
        with self._cv:
            if self._closed:
                return
            self._revision += 1
            self._pending = self._revision, key, work
            self._done = None
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="HandAdvice", daemon=True)
                self._thread.start()
            self._cv.notify()

    def invalidate(self):
        with self._cv:
            self._revision += 1
            self._pending = self._done = None

    def take(self, key):
        with self._cv:
            done, self._done = self._done, None
            if done is not None and done[0] == key:
                return done[1]
            return None

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                revision, key, work = self._pending
                self._pending = None
            try:
                result = work()
            except Exception:
                logging.getLogger(__name__).exception("后台手操建议失败")
                continue
            finally:
                del work
            with self._cv:
                if not self._closed and revision == self._revision:
                    self._done = key, result

    def close(self):
        with self._cv:
            self._closed = True
            self._pending = self._done = None
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=2)
