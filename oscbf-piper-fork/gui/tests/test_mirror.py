"""Part 2: the twin is a standing, single-instance, crash-honest process.

Uses a stand-in script rather than the real `mirror_dual_in_sim`, which would
open CAN. What is under test is the LIFECYCLE — single instance, SIGINT stop,
and above all that a dead process is reported as dead. A toggle that keeps
showing "on" for a twin the operator closed is worse than no toggle: it implies
a live view of the arms that isn't there.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mirror as mirror_mod  # noqa: E402
from mirror import Mirror  # noqa: E402

# Long-lived and SIGINT-clean, like the real mirror's KeyboardInterrupt handler.
STAND_IN = """
import time, sys
print("[stand-in] mirroring", flush=True)
try:
    while True:
        time.sleep(0.05)
except KeyboardInterrupt:
    print("[stand-in] stopped", flush=True)
"""

# Exits by itself almost immediately — stands in for a crash / closed window.
CRASHER = """
import sys
print("[stand-in] dying", flush=True)
sys.exit(3)
"""


@pytest.fixture
def mk(tmp_path, monkeypatch):
    """A Mirror whose ARGV points at a script we control."""
    def _make(source: str) -> Mirror:
        f = tmp_path / "stand_in.py"
        f.write_text(source)
        m = Mirror()
        monkeypatch.setattr(mirror_mod, "ARGV", [str(f)])
        return m
    yield _make


def _wait(pred, timeout=10.0, what="condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.1)
    pytest.fail(f"timed out waiting for {what}")


def test_starts_and_reports_running(mk):
    m = mk(STAND_IN)
    msg = m.start()
    try:
        assert "started" in msg, msg
        _wait(m.is_running, 5, "mirror to be running")
        assert "mirror on" in m.status_md()
    finally:
        m.stop()


def test_second_start_is_a_no_op_not_a_second_window(mk):
    m = mk(STAND_IN)
    m.start()
    try:
        _wait(m.is_running, 5, "first mirror")
        pid = m.proc.pid
        msg = m.start()
        assert "already running" in msg, msg
        assert m.proc.pid == pid, "a second mirror process was spawned"
    finally:
        m.stop()


def test_stop_terminates_it(mk):
    m = mk(STAND_IN)
    m.start()
    _wait(m.is_running, 5, "mirror to start")
    msg = m.stop()
    assert "stopped" in msg or "killed" in msg, msg
    assert not m.is_running()
    assert "mirror off" in m.status_md()


def test_stop_when_not_running_is_inert(mk):
    m = mk(STAND_IN)
    assert m.stop() == "mirror was not running"
    assert not m.is_running()


def test_a_crashed_mirror_reports_off_on_next_poll(mk):
    """The one that matters: the toggle must never lie about a dead twin."""
    m = mk(CRASHER)
    m.start()
    _wait(lambda: not m.is_running(), 10, "the crasher to be reaped")
    assert not m.is_running()
    assert m.last_exit == 3, m.last_exit
    assert "exited on its own" in m.note, m.note
    assert "mirror on" not in m.status_md()


def test_externally_killed_mirror_reports_off(mk):
    """Same, but killed from outside — the operator closing the window."""
    m = mk(STAND_IN)
    m.start()
    _wait(m.is_running, 5, "mirror to start")
    os.killpg(os.getpgid(m.proc.pid), signal.SIGKILL)
    _wait(lambda: not m.is_running(), 10, "the killed mirror to be reaped")
    assert "mirror on" not in m.status_md()


def test_toggle_round_trip(mk):
    m = mk(STAND_IN)
    try:
        m.toggle(True)
        _wait(m.is_running, 5, "toggle on")
        m.toggle(False)
        assert not m.is_running()
        m.toggle(True)
        _wait(m.is_running, 5, "toggle back on")
    finally:
        m.stop()


def test_mirror_is_exempt_from_single_flight(mk):
    """It must neither take nor block runner.Session's slot.

    Read-only observation is not a second commander, and the moment you most
    want the twin is while a command is running.
    """
    from runner import Session
    from argspec import PYTHON

    m = mk(STAND_IN)
    sess = Session()
    try:
        m.start()
        _wait(m.is_running, 5, "mirror to start")
        # A wrapped command still launches with the mirror up.
        ok, msg = sess.launch([PYTHON, "-u", "-c", "print('hello')"], "t")
        assert ok, msg
        _wait(lambda: not sess.is_active(), 30, "the command to finish")
        # ...and the mirror is untouched by that command's lifecycle.
        assert m.is_running(), "mirror died with the wrapped command"
    finally:
        m.stop()
        if sess.is_active():
            sess.abort()


def test_mirror_writes_its_own_log(mk):
    m = mk(STAND_IN)
    m.start()
    try:
        _wait(lambda: m.log_path and m.log_path.exists(), 5, "mirror log")
        assert m.log_path.name.endswith("_mirror.log")
    finally:
        m.stop()
