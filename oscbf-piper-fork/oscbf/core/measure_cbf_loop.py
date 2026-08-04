"""Motion-free probe of the FULL OSCBF compute path on real arm state.

Reads real joint positions from the Piper, runs the OSCBF velocity
safety_filter on them, and times the whole read->solve path. The CBF QP
solve (on CPU-JAX) is the real loop-rate bottleneck - far more than the
(cached, microsecond) CAN reads. This sets the correct control dt.

SAFETY: Sends NO commands to the arm. Enables nothing. Pure read + compute.
The arm does not move. Safe to run in any state.

Run:
    conda activate oscbf
    python measure_cbf_loop.py
"""

import time
import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from piper_control import piper_interface
from oscbf.core.manipulator import load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig


@jax.tree_util.register_static
class PiperLiteVelocityConfig(OSCBFVelocityConfig):
    """Minimal velocity CBF: joint limits + EE workspace box.

    Same family as the sim demos; no obstacle/self-collision spheres so it
    stands alone. Enough to make the QP solve realistic for timing.
    """

    def __init__(self, robot, ee_min, ee_max, margin=0.02):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(ee_min) + margin
        self.ee_max = np.asarray(ee_max) - margin
        super().__init__(robot)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)
        return jnp.concatenate(
            [
                jnp.asarray(self.q_max) - q,
                q - jnp.asarray(self.q_min),
                jnp.asarray(self.ee_max) - ee,
                ee - jnp.asarray(self.ee_min),
            ]
        )

    def alpha(self, h):
        return 10.0 * h


def main():
    print("Loading Piper model + building CBF...")
    robot = load_piper(with_collision=False)  # joint-limit/workspace only
    n = robot.num_joints

    EE_MIN = (0.10, -0.35, 0.05)
    EE_MAX = (0.65, 0.35, 0.75)
    config = PiperLiteVelocityConfig(robot, EE_MIN, EE_MAX)
    cbf = CBF.from_config(config)

    print("Connecting to Piper (read-only)...")
    robot_hw = piper_interface.PiperInterface(can_port="can0")
    for _ in range(10):
        robot_hw.get_joint_positions()

    # A fixed desired joint velocity (as if the nominal controller asked for it)
    qdot_des = jnp.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

    # ---- JIT warm-up: first call compiles, takes seconds ----
    print("JIT-compiling safety_filter (first call is slow)...")
    q0 = jnp.asarray(robot_hw.get_joint_positions())
    t_compile0 = time.perf_counter()
    out = cbf.safety_filter(q0, qdot_des)
    out.block_until_ready() if hasattr(out, "block_until_ready") else None
    t_compile = time.perf_counter() - t_compile0
    print(f"  compile + first solve: {t_compile*1e3:.1f} ms")

    # ---- Timed loop: read real q, solve CBF, (NO command) ----
    n_iters = 500
    read_dts = np.zeros(n_iters)
    solve_dts = np.zeros(n_iters)
    total_dts = np.zeros(n_iters)

    print(f"Timing {n_iters} full read+solve iterations (no motion)...")
    for i in range(n_iters):
        t0 = time.perf_counter()
        q = jnp.asarray(robot_hw.get_joint_positions())
        t1 = time.perf_counter()
        qdot_safe = cbf.safety_filter(q, qdot_des)
        qdot_safe = np.asarray(qdot_safe)  # force device->host sync
        t2 = time.perf_counter()

        read_dts[i] = t1 - t0
        solve_dts[i] = t2 - t1
        total_dts[i] = t2 - t0

    def stats(name, arr):
        print(f"  {name:6s}  median {np.median(arr)*1e3:7.3f} ms   "
              f"p95 {np.percentile(arr,95)*1e3:7.3f} ms   "
              f"max {arr.max()*1e3:7.3f} ms")

    print("\n=== Per-iteration timing (read + CBF solve, NO command) ===")
    stats("read", read_dts)
    stats("solve", solve_dts)
    stats("total", total_dts)

    median_total = np.median(total_dts)
    p95_total = np.percentile(total_dts, 95)
    print(f"\n  full read+solve median: {median_total*1e3:.3f} ms "
          f"-> {1/median_total:.0f} Hz")
    print(f"  full read+solve p95:    {p95_total*1e3:.3f} ms "
          f"-> {1/p95_total:.0f} Hz")

    print("\n=== dt recommendation ===")
    # The real loop also includes the command write (CAN, ~1-3ms). Budget for it.
    est_write_ms = 2.0
    est_loop_ms = p95_total * 1e3 + est_write_ms
    est_loop_hz = 1000.0 / est_loop_ms
    print(f"  read+solve (p95): {p95_total*1e3:.2f} ms")
    print(f"  + estimated write: ~{est_write_ms:.1f} ms")
    print(f"  = estimated full loop: ~{est_loop_ms:.2f} ms -> ~{est_loop_hz:.0f} Hz")
    if est_loop_hz >= 100:
        print(f"  -> 100 Hz (dt=0.010) achievable")
    elif est_loop_hz >= 50:
        print(f"  -> use 50 Hz (dt=0.020) to start")
    else:
        print(f"  -> {est_loop_hz:.0f} Hz; set dt={1/est_loop_hz:.3f} and keep speeds low")
    print("\n  The write cost is still estimated. The first motion test will")
    print("  measure the true closed-loop rate including command_joint_positions.")


if __name__ == "__main__":
    main()
