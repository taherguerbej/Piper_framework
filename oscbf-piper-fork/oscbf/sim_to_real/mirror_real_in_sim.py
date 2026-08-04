"""Hardware -> sim sync: a live digital twin of the real Piper.

Reads the REAL arm's joint positions (read-only - never enables, never
commands) and mirrors them into a PyBullet display of the same URDF at ~50 Hz.

What it's for:
  * URDF-vs-reality check: physically pose the real arm; if the sim pose
    matches what you see, the model is faithful (joint signs, offsets, zeros).
  * Live monitor: run this in one terminal while a hardware control script
    runs in another - watch the sim shadow the real motion.

SAFETY: zero risk. This script only ever reads.

Run:
    python -m oscbf.sim_to_real.mirror_real_in_sim
Stop with Ctrl-C.
"""

from __future__ import annotations

import time
import numpy as np

from piper_control import piper_connect
from oscbf.sim_to_real.env_factory import SimPiperEnv
from oscbf.sim_to_real.piper_real_env import PiperRealEnv


def main(rate_hz: float = 50.0):
    # CAN up (idempotent; may prompt sudo)
    ports = piper_connect.find_ports()
    piper_connect.activate(ports)
    if not piper_connect.active_ports():
        raise SystemExit("No active CAN ports. Is the Piper connected/powered?")

    # Real arm: READ-ONLY (no enable call anywhere in this script)
    real = PiperRealEnv(can_port="can0", verbose=False)
    q0 = real.get_joint_state()
    print(f"[mirror] real arm connected (read-only). q = {np.round(q0, 4)}")

    # Sim twin: mirror mode = display only, no dynamics, ignores commands
    sim = SimPiperEnv(q_init=q0, gui=True, mirror=True, verbose=True)

    print(f"[mirror] mirroring at {rate_hz:.0f} Hz. Move the real arm by hand")
    print(f"[mirror] (if it's unpowered/limp) and watch the sim follow.")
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
                print(f"  q = {np.round(q, 4)}")
                last_print = time.time()
            el = time.perf_counter() - t0
            if el < dt:
                time.sleep(dt - el)
    except KeyboardInterrupt:
        print("\n[mirror] stopped.")


if __name__ == "__main__":
    main()
