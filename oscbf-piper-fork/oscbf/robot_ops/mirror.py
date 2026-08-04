"""READ-ONLY module: hardware -> sim digital twin. Never enables, never moves.

Reads the real arm's joint positions and mirrors them into a PyBullet display
of the same URDF (~50 Hz). Use it as a URDF-vs-reality check (hand-pose the
limp arm, watch the twin) or as a live monitor beside a control script.
"""

from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("robot_ops.mirror")


def run_mirror(can_port: str = "can0", rate_hz: float = 50.0) -> int:
    """Blocking mirror loop; Ctrl-C to stop. Returns process exit code."""
    from oscbf.robot_ops.preflight import run_preflight

    report = run_preflight(can_port)
    if not report.ok:
        print(report.summary())
        return 1

    from oscbf.sim_to_real.env_factory import SimPiperEnv
    from oscbf.sim_to_real.piper_real_env import PiperRealEnv

    real = PiperRealEnv(can_port=can_port, verbose=False)  # read-only connect
    q0 = real.get_joint_state()
    print(f"[mirror] real arm connected (read-only). q = {np.round(q0, 4)}")

    sim = SimPiperEnv(q_init=q0, gui=True, mirror=True, verbose=True)
    print(f"[mirror] mirroring at {rate_hz:.0f} Hz. Ctrl-C to stop.")

    dt = 1.0 / rate_hz
    last_print = time.time()
    try:
        while True:
            t0 = time.perf_counter()
            q = real.get_joint_state()
            sim.set_mirror_q(q)
            sim.step()  # rendering only; mirror motors are zero-force
            if time.time() - last_print > 2.0:
                print(f"  q = {np.round(q, 4)}")
                last_print = time.time()
            el = time.perf_counter() - t0
            if el < dt:
                time.sleep(dt - el)
    except KeyboardInterrupt:
        print("\n[mirror] stopped (nothing to hold - never enabled).")
    return 0
