"""Hardware -> sim sync: a live digital twin of BOTH real Pipers.

Dual-arm version of oscbf/sim_to_real/mirror_real_in_sim.py. Reads BOTH real
arms' joint positions (read-only - never enables, never commands) and mirrors
them into one PyBullet display of the dual rig at ~50 Hz.

What it's for:
  * URDF-vs-reality check: physically pose the real arms; if the sim poses
    match what you see, the model is faithful (joint signs, offsets, zeros,
    AND the base placement: left at +sep/2 y, right at -sep/2 y).
  * Live monitor: run this in one terminal while a dual-arm control script
    runs in another - watch the sim shadow the real motion.

SAFETY: zero risk. This script only ever reads.

Run:
    python -m oscbf.dual_arm.mirror_dual_in_sim
Stop with Ctrl-C.
"""

from __future__ import annotations

import time
import numpy as np

from piper_control import piper_connect
from oscbf.dual_arm.dual_env import DualSimPiperEnv, DualPiperRealEnv, N_DOF
from oscbf.dual_arm.can_ports import resolve_can_ports

# canN interface names are assigned by USB enumeration order and are NOT stable
# across reboots/replugs (seen swapped 2026-07-21 and 2026-07-23). Arms are
# resolved by each adapter's USB SERIAL instead - see oscbf/dual_arm/can_ports.py.
# (This module used to key on the USB socket path, which is itself fragile: the
# sysfs bus prefix is `1-` on some boots and `3-` on others.)
BASE_SEP = 0.32      # measured center-to-center base separation [m], 2026-07-16


def main(rate_hz: float = 50.0):
    # CAN up (idempotent; may prompt sudo)
    ports = piper_connect.find_ports()
    piper_connect.activate(ports)
    if not piper_connect.active_ports():
        raise SystemExit("No active CAN ports. Are both Pipers connected/powered?")

    can_left, can_right = resolve_can_ports()

    # Real arms: READ-ONLY (no enable call anywhere in this script)
    real = DualPiperRealEnv(can_port_left=can_left, can_port_right=can_right,
                            verbose=False)
    q0 = real.get_joint_state()
    print(f"[mirror] both arms connected (read-only).")
    print(f"[mirror]   left  ({can_left}): q = {np.round(q0[:N_DOF], 4)}")
    print(f"[mirror]   right ({can_right}): q = {np.round(q0[N_DOF:], 4)}")

    # Sim twin: mirror mode = display only, no dynamics, ignores commands.
    # Base offsets use the training-URDF convention (left +y, right -y).
    off_l = (0.0, +BASE_SEP / 2.0, 0.0)
    off_r = (0.0, -BASE_SEP / 2.0, 0.0)
    sim = DualSimPiperEnv(q_init_left=tuple(q0[:N_DOF]),
                          q_init_right=tuple(q0[N_DOF:]),
                          offset_left=off_l, offset_right=off_r,
                          gui=True, mirror=True, verbose=True)

    print(f"[mirror] mirroring at {rate_hz:.0f} Hz. Move the real arms by hand")
    print(f"[mirror] (if unpowered/limp) and watch the sim follow.")
    print(f"[mirror] Ctrl-C to stop.")

    dt = 1.0 / rate_hz
    last_print = time.time()
    try:
        while True:
            t0 = time.perf_counter()
            q = real.get_joint_state()
            sim.set_mirror_q(q)
            sim.step()  # advances rendering only; motors are zero-force
            if time.time() - last_print > 2.0:
                print(f"  L = {np.round(q[:N_DOF], 4)}  R = {np.round(q[N_DOF:], 4)}")
                last_print = time.time()
            el = time.perf_counter() - t0
            if el < dt:
                time.sleep(dt - el)
    except KeyboardInterrupt:
        print("\n[mirror] stopped (nothing to hold - never enabled).")


if __name__ == "__main__":
    main()
