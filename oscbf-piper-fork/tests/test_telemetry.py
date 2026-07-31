"""Unit tests for oscbf.robot_ops.telemetry — no hardware, no wall-clock time.

Covers the three sequences named in the hardening task: zeros-then-real,
partial-frame, and never-populates timeout. Plus the regression that motivated
the module (VERIFICATION_findings.md, A1).
"""

import numpy as np
import pytest

from oscbf.robot_ops.telemetry import (
    TelemetryTimeout,
    read_joint_positions_settled,
    read_dual_positions_settled,
)

REAL = [-0.1195, 0.0269, -0.1005, 0.0, 0.2530, -0.5222]   # a real logged pose
ZEROS = [0.0] * 6
PARTIAL = [-0.1195, 0.0269, -0.1005, 0.0, 0.0, 0.0]       # j4-j6 frame missing
PARTIAL_LOW = [0.0, 0.0, 0.0, 0.0, 0.2530, -0.5222]       # j1-j3 frame missing


class FakeArm:
    """Replays a scripted sequence; repeats the last entry forever."""

    def __init__(self, sequence):
        self.sequence = [list(s) for s in sequence]
        self.calls = 0

    def get_joint_positions(self):
        i = min(self.calls, len(self.sequence) - 1)
        self.calls += 1
        return list(self.sequence[i])


class FakeClock:
    """Monotonic clock advanced only by sleep() — tests run instantly."""

    def __init__(self):
        self.t = 0.0

    def sleep(self, dt):
        self.t += dt

    def monotonic(self):
        return self.t


def settled(arm, **kw):
    clock = FakeClock()
    kw.setdefault("sleep", clock.sleep)
    kw.setdefault("monotonic", clock.monotonic)
    return read_joint_positions_settled(arm, **kw)


def test_zeros_then_real_waits_for_population():
    """The exact bug: cached reads return zeros, then telemetry lands."""
    arm = FakeArm([ZEROS] * 8 + [REAL])
    q = settled(arm)
    np.testing.assert_allclose(q, REAL)
    assert arm.calls > 8, "should have kept polling through the zero phase"


def test_partial_frame_rejected_until_complete():
    """j4-j6 zero-filled is a partial CAN frame, not a pose."""
    arm = FakeArm([PARTIAL] * 6 + [REAL])
    q = settled(arm)
    np.testing.assert_allclose(q, REAL)


def test_partial_frame_low_group_rejected():
    """The mirror case: j1-j3 still zero-filled."""
    arm = FakeArm([PARTIAL_LOW] * 6 + [REAL])
    np.testing.assert_allclose(settled(arm), REAL)


def test_partial_frame_is_not_caught_by_a_count_of_four():
    """Regression guard for the spec deviation documented in telemetry.py.

    PARTIAL has only THREE exact zeros, so a '>=4 zeros' rule would accept it.
    Frame-group detection is what actually catches it.
    """
    assert sum(1 for v in PARTIAL if v == 0.0) == 3
    arm = FakeArm([PARTIAL])
    with pytest.raises(TelemetryTimeout, match="partial CAN frame"):
        settled(arm, timeout=0.5)


def test_single_exact_zero_is_accepted():
    """A lone 0.0 is normal on this rig (j4 reads exactly 0.0) — must not reject."""
    np.testing.assert_allclose(settled(FakeArm([REAL])), REAL)


def test_never_populates_times_out():
    arm = FakeArm([ZEROS])
    with pytest.raises(TelemetryTimeout) as exc:
        settled(arm, timeout=1.0, port="can1")
    msg = str(exc.value)
    assert "can1" in msg                     # names the port
    assert "all-zeros" in msg                # names the reason
    assert "[0.0, 0.0, 0.0" in msg           # shows the last read


def test_unstable_readings_rejected_then_accepted():
    """A moving joint must not be latched; once still, it is."""
    jitter = [[0.0, 0.5, 0.0, 0.1, 0.2, 0.3 + 0.05 * k] for k in range(6)]
    arm = FakeArm(jitter + [REAL])
    np.testing.assert_allclose(settled(arm), REAL)


def test_unstable_forever_times_out():
    jitter = [[0.0, 0.5, 0.0, 0.1, 0.2, 0.3 + 0.05 * (k % 7)] for k in range(40)]
    arm = FakeArm(jitter)
    with pytest.raises(TelemetryTimeout, match="unstable"):
        settled(arm, timeout=0.4)


def test_nan_rejected():
    arm = FakeArm([[float("nan")] * 6] * 4 + [REAL])
    np.testing.assert_allclose(settled(arm), REAL)


def test_window_is_consecutive_not_cumulative():
    """A bad sample must clear the window, not merely be skipped."""
    arm = FakeArm([REAL, REAL, ZEROS, REAL, REAL, REAL, REAL, REAL])
    q = settled(arm, n=5)
    np.testing.assert_allclose(q, REAL)
    # 2 good + 1 bad (clears) + 5 more good = 8 reads minimum
    assert arm.calls >= 8


def test_dual_read_reports_which_arm_failed():
    good, bad = FakeArm([REAL]), FakeArm([ZEROS])
    clock = FakeClock()
    with pytest.raises(TelemetryTimeout, match="can0"):
        read_dual_positions_settled(good, bad, port_left="can1", port_right="can0",
                                    timeout=0.5, sleep=clock.sleep,
                                    monotonic=clock.monotonic)
