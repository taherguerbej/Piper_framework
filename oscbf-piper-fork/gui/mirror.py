"""The PyBullet twin as a standing window, not a wrapped command.

`mirror_dual_in_sim` reads both arms and draws them. It never enables, never
commands, never writes a CAN frame (see its module docstring, and note it holds
nothing on exit: "stopped - nothing to hold - never enabled"). That makes it
categorically different from everything in runner.Session:

  * IT IS EXEMPT FROM SINGLE-FLIGHT, on purpose. Single-flight exists because
    two processes COMMANDING the arms at once is a hazard. A read-only observer
    is not a second commander, and the moment you most want to watch the twin is
    while a command is running. Making it wait for the slot would defeat the
    feature. It neither takes nor blocks the slot.
  * Its lifetime is the operator's, not a command's. Toggle on, run five
    commands, toggle off.

WHY NOT introspected like the other entry points: it has no argparse, so
`python -m ... --help` would EXECUTE it and open CAN (caught 2026-08-04, see
argspec.assert_introspectable). It is launched verbatim with no flags.

Stopping is SIGINT to the process group, matching every other stop path in this
console: the script's own KeyboardInterrupt handler closes PyBullet cleanly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from argspec import PYTHON, REPO
from runner import LOG_DIR

ARGV = ["-m", "oscbf.dual_arm.mirror_dual_in_sim"]

# How long to let the script's own Ctrl-C cleanup run before escalating.
_SIGINT_GRACE_S = 3.0


class Mirror:
    """Single-instance lifecycle for the read-only twin."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log_fh = None
        self._started: datetime | None = None
        self.last_exit: int | None = None
        self.note: str = ""
        self._lock = threading.Lock()

    # ------------------------------------------------------------- state
    def is_running(self) -> bool:
        """True only if the process is actually alive.

        Also REAPS a process that died on its own (crash, or the operator
        closed the PyBullet window), so the toggle can never keep showing "on"
        for something that is gone.
        """
        with self._lock:
            return self._is_running_locked()

    def _is_running_locked(self) -> bool:
        if self.proc is None:
            return False
        if self.proc.poll() is None:
            return True
        # Died without us asking: record it once, then forget the process.
        if self.last_exit is None:
            self.last_exit = self.proc.returncode
            self.note = (f"mirror exited on its own (code {self.last_exit}) — "
                         "window closed or it crashed; see its log")
        self._close_log_locked()
        self.proc = None
        return False

    # ------------------------------------------------------------- start
    def start(self) -> str:
        with self._lock:
            if self._is_running_locked():
                return "mirror already running (not starting a second one)"
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_path = LOG_DIR / f"{stamp}_mirror.log"
            self.last_exit = None
            try:
                self._log_fh = open(self.log_path, "wb")
                self.proc = subprocess.Popen(
                    [PYTHON, "-u", *ARGV], cwd=str(REPO),
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_fh, stderr=subprocess.STDOUT,
                    env=dict(os.environ, PYTHONUNBUFFERED="1"),
                    # Own process group, so SIGINT reaches it exactly as a
                    # terminal Ctrl-C would — same contract as runner.Session.
                    start_new_session=True,
                )
            except Exception as e:                            # noqa: BLE001
                self._close_log_locked()
                self.proc = None
                self.note = f"mirror failed to start: {e}"
                return self.note
            self._started = datetime.now()
            self.note = ""
            return f"mirror started (pid {self.proc.pid}), log {self.log_path.name}"

    # -------------------------------------------------------------- stop
    def stop(self) -> str:
        with self._lock:
            if not self._is_running_locked():
                self.note = ""
                return "mirror was not running"
            proc = self.proc
            assert proc is not None
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except (ProcessLookupError, PermissionError) as e:
                self.note = f"could not signal mirror: {e}"
                return self.note

        # Wait OUTSIDE the lock: is_running() must stay answerable meanwhile.
        end = time.monotonic() + _SIGINT_GRACE_S
        while time.monotonic() < end and proc.poll() is None:
            time.sleep(0.1)

        with self._lock:
            if proc.poll() is None:
                # Its own cleanup had its chance; this is a viewer, not the arms.
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                msg = "mirror did not exit on SIGINT — killed"
            else:
                msg = "mirror stopped (SIGINT; it holds nothing, never enabled)"
            self._close_log_locked()
            self.proc = None
            self.last_exit = None      # operator-requested: not a crash
            self.note = ""
            return msg

    def toggle(self, want_on: bool) -> str:
        return self.start() if want_on else self.stop()

    # ------------------------------------------------------------ report
    def status_md(self) -> str:
        running = self.is_running()
        if running and self._started:
            return (f"🪞 **mirror on** <sub>since "
                    f"{self._started.strftime('%H:%M:%S')}, read-only</sub>")
        if self.note:
            return f"🪞 <sub>{self.note}</sub>"
        return "🪞 <sub>mirror off</sub>"

    def _close_log_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None


MIRROR = Mirror()
