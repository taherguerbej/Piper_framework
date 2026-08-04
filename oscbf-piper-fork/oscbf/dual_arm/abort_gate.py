"""Tracking-error abort gate for replay and deploy loops.

THE FAILURE THIS PREVENTS (CALIBRATION_REPORT_j6.md sec.2): on 2026-07-23 a live
replay diverged steadily — the time-indexed reference marched on while the right
wrist was physically blocked, so the tracking bridge kept commanding maximum
velocity into steel until the motor driver faulted and the arm self-disabled.
Nothing in the loop noticed; the run completed its full step count.

    [  0.0s] track_err=0.049 rad
    [  4.0s] track_err=0.318 rad
    [  8.0s] track_err=0.926 rad    <- motor error [5], self-disable

THRESHOLD RATIONALE (VERIFICATION_findings.md): a healthy live replay sits at
<= 0.05 rad (measured 2026-07-27: flat 0.048 across the run, worst 0.050). The
failure reached 1.049. The 0.15 rad default is ~3x observed-normal and ~7x below
the known failure — wide enough not to trip on the mild upward drift real runs
show, tight enough to catch a block long before a fault.

The gate is SUSTAINED, not instantaneous: a single noisy sample must not stop a
run, so the error has to stay over threshold for `window_s` (default 0.5 s).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_DOF = 6

DEFAULT_TRACK_ERR_ABORT = 0.15   # rad
DEFAULT_ABORT_WINDOW_S = 0.5     # s sustained before firing


def joint_label(idx: int) -> str:
    """12-DOF index -> 'LEFT j4' / 'RIGHT j2' (1-indexed joints, as operators use)."""
    arm = "LEFT" if idx < N_DOF else "RIGHT"
    return f"{arm} j{idx % N_DOF + 1}"


@dataclass
class AbortInfo:
    joint_index: int
    joint_name: str
    err: float
    q_ref: float
    q_act: float
    held_s: float
    barrier_state: str = ""

    def report(self) -> str:
        stall = np.isnan(self.q_ref)   # StallAbortGate has no reference pose
        if stall:
            head = (f"[abort] STALL ABORT — {self.joint_name} commanded but only "
                    f"moved {self.err:.4f} rad in {self.held_s:.2f} s")
            detail = f"[abort]   actual {self.q_act:+.4f} rad (no reference: closed-loop)"
        else:
            head = (f"[abort] TRACKING ABORT — {self.joint_name} off by "
                    f"{self.err:.3f} rad for {self.held_s:.2f} s")
            detail = (f"[abort]   reference {self.q_ref:+.4f} rad   "
                      f"actual {self.q_act:+.4f} rad")
        return (
            "\n" + "=" * 64 + "\n"
            + head + "\n" + detail + "\n"
            f"[abort]   barrier state: {self.barrier_state or 'n/a'}\n"
            "[abort] Commands STOPPED, both arms holding. The arm is most likely\n"
            "[abort] physically blocked (obstruction, wrong start pose, or a joint\n"
            "[abort] frame mismatch). Do NOT re-run until you know which.\n"
            + "=" * 64
        )


class TrackingAbortGate:
    """Fires when max per-joint |q_ref - q| stays above threshold for a window."""

    def __init__(self, dt: float,
                 threshold: float = DEFAULT_TRACK_ERR_ABORT,
                 window_s: float = DEFAULT_ABORT_WINDOW_S):
        self.dt = float(dt)
        self.threshold = float(threshold)
        self.window_s = float(window_s)
        self.needed = max(1, int(round(self.window_s / self.dt)))
        self.count = 0
        self.worst = 0.0

    def update(self, q_ref, q) -> AbortInfo | None:
        """Feed one step. Returns AbortInfo when the gate fires, else None."""
        err = np.abs(np.asarray(q_ref, float) - np.asarray(q, float))
        idx = int(err.argmax())
        m = float(err[idx])
        self.worst = max(self.worst, m)
        if m > self.threshold:
            self.count += 1
        else:
            self.count = 0
            return None
        if self.count < self.needed:
            return None
        return AbortInfo(
            joint_index=idx,
            joint_name=joint_label(idx),
            err=m,
            q_ref=float(np.asarray(q_ref, float)[idx]),
            q_act=float(np.asarray(q, float)[idx]),
            held_s=self.count * self.dt,
        )


class StallAbortGate:
    """Deploy-loop analogue of TrackingAbortGate: 'commanding, but not moving'.

    WHY A DIFFERENT GATE: the task spec asks for the tracking-error gate in the
    deploy loop too, but deploy has no reference trajectory. Its 'reference' is
    the policy's q_des, which is an ATTRACTOR, not a pose the arm is expected to
    reach — the v3 policy emits saturating targets, so |q_des - q| measures
    ~4.93 rad in normal operation (K_BRIDGE=5.0 against the 8-25 rad/s qdot_des
    documented in VERIFICATION_findings.md A3). A 0.15 rad threshold there would
    abort every run on step one.

    The failure the gate exists to catch is the same, though: commanding
    substantial velocity into a joint that is not moving. So deploy checks that
    directly — a joint commanded above `cmd_min` whose total travel over the
    window stays under `motion_min` is stalled.

    Travel is measured across the whole window (max-min), not per-step, because
    per-step motion at 100 Hz is below encoder resolution.
    """

    def __init__(self, dt: float, cmd_min: float = 0.02,
                 motion_min: float = 0.005, window_s: float = DEFAULT_ABORT_WINDOW_S):
        from collections import deque
        self.dt = float(dt)
        self.cmd_min = float(cmd_min)
        self.motion_min = float(motion_min)
        self.window_s = float(window_s)
        self.n = max(2, int(round(self.window_s / self.dt)))
        self._q = deque(maxlen=self.n)
        self._cmd = deque(maxlen=self.n)

    def update(self, qdot_cmd, q) -> AbortInfo | None:
        self._q.append(np.asarray(q, float).copy())
        self._cmd.append(np.abs(np.asarray(qdot_cmd, float)) > self.cmd_min)
        if len(self._q) < self.n:
            return None
        Q = np.asarray(self._q)
        C = np.asarray(self._cmd)
        travel = Q.max(axis=0) - Q.min(axis=0)
        stalled = C.all(axis=0) & (travel < self.motion_min)
        if not stalled.any():
            return None
        idx = int(np.argmax(stalled))
        return AbortInfo(
            joint_index=idx,
            joint_name=joint_label(idx),
            err=float(travel[idx]),
            q_ref=float("nan"),
            q_act=float(Q[-1, idx]),
            held_s=self.window_s,
        )


def add_abort_gate_args(ap):
    """Shared CLI flags, so every runner spells them the same way."""
    ap.add_argument("--abort-track-err", type=float,
                    default=DEFAULT_TRACK_ERR_ABORT,
                    help="abort if max per-joint tracking error [rad] stays above "
                         f"this (default {DEFAULT_TRACK_ERR_ABORT}; normal runs "
                         "sit <=0.05, the 07-23 failure hit 1.049). 0 disables.")
    ap.add_argument("--abort-window", type=float, default=DEFAULT_ABORT_WINDOW_S,
                    help="seconds the error must stay above --abort-track-err "
                         f"before aborting (default {DEFAULT_ABORT_WINDOW_S})")
    return ap
