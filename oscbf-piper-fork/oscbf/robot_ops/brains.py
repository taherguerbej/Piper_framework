"""SIM-ONLY module (pure math): nominal policies and the acceleration limiter.

Ported in behavior from run_filtered_smooth.py. A "brain" is any callable
q -> qdot_des; the OSCBF filter downstream is what keeps the arm safe.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Brain = Callable[[np.ndarray], np.ndarray]


def ou_random_policy(n: int = 6, sigma: float = 0.12, theta: float = 1.0,
                     dt: float = 0.01, qdot_clip: float = 0.3,
                     seed: int | None = None) -> Brain:
    """Ornstein-Uhlenbeck random walk in joint-velocity space."""
    rng = np.random.default_rng(seed)
    v = np.zeros(n)

    def compute_nominal(q: np.ndarray) -> np.ndarray:
        nonlocal v
        v = v - theta * v * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        return np.clip(v, -qdot_clip, qdot_clip)

    return compute_nominal


def waypoint_minjerk_policy(q_min, q_max, dt: float = 0.01,
                            qdot_clip: float = 0.3, seg_time: float = 3.0,
                            margin: float = 0.15,
                            seed: int | None = None) -> Brain:
    """Minimum-jerk waypoint brain: random joint targets, quintic profiles.

    Smooth by construction (zero velocity & accel at each waypoint). Targets
    need not be collision-free - the filter handles safety.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(q_min, float) + margin
    hi = np.asarray(q_max, float) - margin
    lo = np.minimum(lo, hi - 1e-3)  # guard if range < 2*margin

    state = {"q0": None, "q1": None, "t": 0.0, "T": float(seg_time)}

    def _new_segment(q_start):
        state["q0"] = np.asarray(q_start, float).copy()
        state["q1"] = rng.uniform(lo, hi)
        state["t"] = 0.0

    def compute_nominal(q: np.ndarray) -> np.ndarray:
        if state["q0"] is None:
            _new_segment(q)
        state["t"] += dt
        s = min(state["t"] / state["T"], 1.0)
        # quintic min-jerk velocity: (q1-q0)*(30 s^2 - 60 s^3 + 30 s^4)/T
        dq = state["q1"] - state["q0"]
        vel = dq * (30 * s**2 - 60 * s**3 + 30 * s**4) / state["T"]
        if s >= 1.0:
            _new_segment(state["q1"])
        return np.clip(vel, -qdot_clip, qdot_clip)

    return compute_nominal


class AccelLimiter:
    """Slew-rate clamp on the executed velocity: |dqdot| <= accel_max * dt.

    Applied POST-filter so the executed command is continuous by construction
    regardless of what the brain asks or how the filter intervenes (H7).
    """

    def __init__(self, accel_max: float, dt: float, n: int = 6):
        self.amax = float(accel_max)
        self.dt = float(dt)
        self.prev = np.zeros(n)

    def __call__(self, qdot) -> np.ndarray:
        qdot = np.asarray(qdot, float)
        dv_max = self.amax * self.dt
        dv = np.clip(qdot - self.prev, -dv_max, dv_max)
        self.prev = self.prev + dv
        return self.prev.copy()

    def reset(self, v0=None) -> None:
        self.prev = np.zeros_like(self.prev) if v0 is None else np.asarray(v0, float)
