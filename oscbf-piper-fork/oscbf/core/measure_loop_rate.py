"""Read-only timing probe for the real Piper arm.

Measures how fast we can poll joint positions over CAN. This sets the
achievable control-loop rate, which determines the correct `dt` for the
velocity->position integration in PiperRealEnv.

SAFETY: This script sends NO commands and enables nothing. It only reads
joint positions in a loop and reports timing. Safe to run in any arm state.

Run:
    conda activate oscbf
    python measure_loop_rate.py
"""

import time
import numpy as np
from piper_control import piper_interface


def main():
    print("Connecting to Piper (read-only)...")
    robot = piper_interface.PiperInterface(can_port="can0")

    # Warm up - first few CAN reads are often slow / cold
    for _ in range(10):
        robot.get_joint_positions()

    n_reads = 1000
    dts = np.zeros(n_reads)

    print(f"Timing {n_reads} position reads...")
    q_prev = np.array(robot.get_joint_positions())
    max_drift = 0.0

    for i in range(n_reads):
        t0 = time.perf_counter()
        q = np.array(robot.get_joint_positions())
        dts[i] = time.perf_counter() - t0
        # Track whether q is actually changing (it should not - arm at rest)
        drift = np.abs(q - q_prev).max()
        max_drift = max(max_drift, drift)
        q_prev = q

    # Statistics
    mean_dt = dts.mean()
    median_dt = np.median(dts)
    p95_dt = np.percentile(dts, 95)
    p99_dt = np.percentile(dts, 99)
    max_dt = dts.max()

    print("\n=== Read timing (per get_joint_positions call) ===")
    print(f"  mean:    {mean_dt*1e3:7.3f} ms   ->  {1/mean_dt:7.1f} Hz")
    print(f"  median:  {median_dt*1e3:7.3f} ms   ->  {1/median_dt:7.1f} Hz")
    print(f"  p95:     {p95_dt*1e3:7.3f} ms")
    print(f"  p99:     {p99_dt*1e3:7.3f} ms")
    print(f"  max:     {max_dt*1e3:7.3f} ms  (worst-case single read)")
    print(f"\n  max position drift during test: {max_drift:.6f} rad")
    print(f"  (should be ~0 if arm is truly at rest)")

    # Recommendation
    print("\n=== Recommendation ===")
    # Use p95 as the conservative per-read cost; real loop adds CBF solve + write
    safe_loop_hz = 1.0 / (p95_dt * 3)  # rough: read + solve + write ~ 3x read cost
    print(f"  A read costs ~{median_dt*1e3:.1f} ms (median).")
    print(f"  A full loop (read + CBF solve + write) will cost more.")
    print(f"  Conservative starting loop rate guess: {safe_loop_hz:.0f} Hz")
    if safe_loop_hz >= 100:
        print(f"  -> 100 Hz (dt=0.01) looks achievable.")
    elif safe_loop_hz >= 50:
        print(f"  -> 50 Hz (dt=0.02) looks safer to start.")
    else:
        print(f"  -> Below 50 Hz. Reads are slow; investigate before closed-loop.")
    print("\n  NOTE: This only times reads. The real gate is the FULL loop")
    print("  (read + safety_filter + command). We measure that next, with the")
    print("  CBF in the loop but still no motion.")


if __name__ == "__main__":
    main()
