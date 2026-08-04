"""Settled joint-position reads for the real Piper.

WHY THIS EXISTS (see VERIFICATION_findings.md, A1): `get_joint_positions()` is a
CACHED accessor — `piper_control/piper_interface.py:532` returns the SDK's
last-received message struct, which is zero-filled until CAN frames land. The
common idiom

    for _ in range(10):        # "warm up cached reads"
        robot.get_joint_positions()

settles nothing: ten reads of a cached property complete in microseconds, all
returning the same not-yet-populated struct. Seeds read that way came back
all-zeros or half-populated, and an all-zeros seed starts the sim OUTSIDE the
90% joint envelope — which is why every replay of a `--from-real` recording
skipped its first ~118 steps.

This module is the one correct implementation. The reference pattern was
`zero_j6.py::_warmup_reads` (n reads with a real sleep between them, plus
caller-side all-zeros and stability rejection); that behaviour is preserved here
and generalised.

A read is accepted only when `n` CONSECUTIVE samples are all plausible and
mutually stable. Anything else keeps polling until `timeout`, then raises —
seeding a controller with a garbage pose is worse than failing loudly.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

N_JOINTS = 6

# The Piper reports joint feedback in THREE CAN frames of TWO joints each:
#     0x2A5 -> j1,j2    0x2A6 -> j3,j4    0x2A7 -> j5,j6
# A read taken between them has some groups populated and the rest still
# zero-filled. That is the partial-frame signature (VERIFICATION_findings.md,
# A1).
#
# CORRECTION (2026-08-04): A1 recorded this split as two frames of j1-j3 /
# j4-j6, and FRAME_GROUPS encoded that as ((0,3),(3,6)). It is wrong. Verified
# on the wire: can1 sent 0x2A7 = 00 00 03 E1 FF FF D3 FE, which decodes as
# big-endian int32 pairs in 0.001-degree units to j5=+0.0173, j6=-0.1966 rad --
# exactly the two values the SDK reported for that arm at that moment. The old
# grouping still detected a fully-unpopulated read, but misnamed which joints
# were missing, which sent the 2026-08-04 encoder investigation off in the
# wrong direction. `tools/watch_joint_frames.py` decodes these frames directly.
FRAME_GROUPS = ((0, 2), (2, 4), (4, 6))
FRAME_GROUP_NAMES = ("j1-j2", "j3-j4", "j5-j6")

DEFAULT_N = 5
DEFAULT_SETTLE = 0.02          # s between samples; matches zero_j6._warmup_reads
# SDK receive threads occasionally need several seconds after ConnectPort() to
# deliver both joint-frame groups, especially just after a CAN interface has
# been brought up.  This is a startup *wait*, not a relaxation of validation:
# every accepted sample still has to be complete and stable.
DEFAULT_TIMEOUT = 10.0         # s
DEFAULT_STABILITY_TOL = 0.005  # rad, per-joint std across the window

# The task spec proposed "reject if >=4 joints are exactly 0.0". That rule does
# NOT catch the partial frame we actually observed:
#     [-0.1195, 0.0269, -0.1005, 0., 0., 0.]   <- 0x2A7 missing = only 3 zeros
# so partial-frame detection is done per FRAME GROUP instead, and the >=4 rule
# is kept as an additional trigger. Note a single exact zero is NORMAL (real
# populated reads on this rig show j4 == 0.0), so only whole-group zeros count.
# With pair grouping that costs one thing: a genuine pose holding TWO adjacent
# joints at exactly 0.0 would be misread as a partial frame. At 0.001-degree
# encoder resolution that is rare -- runA_replay_v3.npz (1000 live steps) has
# j4 exactly 0.0 once and j3 never -- and failing loudly beats a bad seed.
MANY_ZEROS_THRESHOLD = 4


class TelemetryTimeout(RuntimeError):
    """Raised when no settled, plausible joint read arrived before the timeout."""


def _implausible(q: np.ndarray) -> str | None:
    """Return a reason string if this sample must be rejected, else None."""
    if q.shape != (N_JOINTS,):
        return f"expected {N_JOINTS} joints, got shape {q.shape}"
    if not np.all(np.isfinite(q)):
        return f"non-finite values {q.tolist()}"
    zero_groups = [bool(np.all(q[a:b] == 0.0)) for a, b in FRAME_GROUPS]
    if all(zero_groups):
        return "all-zeros (telemetry not populated yet)"
    if any(zero_groups):
        which = ", ".join(name for name, z in zip(FRAME_GROUP_NAMES, zero_groups)
                          if z)
        return f"partial CAN frame ({which} still zero-filled)"
    if int(np.sum(q == 0.0)) >= MANY_ZEROS_THRESHOLD:
        return f"{int(np.sum(q == 0.0))} joints at exactly 0.0 (suspect partial read)"
    return None


def sample_joint_positions(robot, *, n: int = DEFAULT_N,
                           settle: float = DEFAULT_SETTLE,
                           sleep=time.sleep) -> np.ndarray:
    """Return an (n, 6) array of n primed reads, `settle` seconds apart.

    The low-level primitive: samples unconditionally and applies no acceptance
    policy, leaving validation to the caller. `zero_j6._warmup_reads` is built
    on this so it keeps its own bespoke abort messages; most callers want
    `read_joint_positions_settled` instead.
    """
    reads = []
    for _ in range(max(n, 1)):
        reads.append(np.asarray(robot.get_joint_positions(), dtype=float))
        sleep(settle)
    return np.asarray(reads)


def read_joint_positions_settled(
    robot,
    *,
    n: int = DEFAULT_N,
    settle: float = DEFAULT_SETTLE,
    timeout: float = DEFAULT_TIMEOUT,
    stability_tol: float = DEFAULT_STABILITY_TOL,
    port: str | None = None,
    sleep=time.sleep,
    monotonic=time.monotonic,
) -> np.ndarray:
    """Return a settled (6,) joint vector, or raise TelemetryTimeout.

    Accepts only after `n` consecutive samples that are each plausible (finite,
    not all-zeros, not a partial CAN frame) AND mutually stable (per-joint std
    <= `stability_tol`). Any rejected sample clears the window.

    `sleep`/`monotonic` are injectable so unit tests need no wall-clock time.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    label = f" on {port}" if port else ""
    deadline = monotonic() + timeout
    window: deque[np.ndarray] = deque(maxlen=n)
    last: np.ndarray | None = None
    reason = "no read completed"

    while monotonic() < deadline:
        q = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)
        last = q
        bad = _implausible(q)
        if bad is not None:
            reason = bad
            window.clear()          # consecutive, not cumulative
            sleep(settle)
            continue
        window.append(q)
        if len(window) == n:
            arr = np.asarray(window)
            std = arr.std(axis=0)
            if np.all(std <= stability_tol):
                return arr[-1].copy()
            reason = (f"unstable across {n} reads "
                      f"(max per-joint std {std.max():.4f} > {stability_tol})")
        sleep(settle)

    shown = "none" if last is None else np.round(last, 4).tolist()
    raise TelemetryTimeout(
        f"[telemetry] no settled joint read{label} within {timeout:.1f}s "
        f"(needed {n} consecutive stable, plausible samples). "
        f"Last reason: {reason}. Last read: {shown}. "
        "Check the arm is powered and the CAN bus is up "
        "(`ip -br link show type can`); if the arm is genuinely parked at "
        "exactly zero on one CAN frame group, raise --timeout or read after "
        "moving it slightly.")


def read_dual_positions_settled(robot_left, robot_right, *,
                                port_left: str | None = None,
                                port_right: str | None = None,
                                **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Settled reads for both arms. Raises on the first arm that fails."""
    qL = read_joint_positions_settled(robot_left, port=port_left, **kwargs)
    qR = read_joint_positions_settled(robot_right, port=port_right, **kwargs)
    return qL, qR
