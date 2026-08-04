"""Backend-agnostic OSCBF control loop.

The SAME loop drives simulation and hardware. Only the `env` differs:
    sim:   PiperVelocityControlEnv   (PyBullet backend)
    real:  PiperRealEnv              (CAN backend)

Layers, all identical across sim/real:
    1. compute_nominal(q) -> qdot_des     (the "brain": P-controller, OSC, RL)
    2. cbf.safety_filter(q, qdot_des)     (OSCBF safety filter)
    3. env.apply_control(qdot_safe)       (execute)

Differences handled by `is_real`:
    - sim advances time with env.step(); reality steps itself
    - hardware needs real-time rate limiting (sleep to hold target dt)
"""

from __future__ import annotations

import time
import numpy as np


def run_oscbf_loop(
    env,
    cbf,
    compute_nominal,          # callable: q (np.ndarray) -> qdot_des (np.ndarray)
    dt: float = 0.01,
    max_steps: int | None = None,
    is_real: bool = False,
    rate_limit: bool = True,  # hold target dt on hardware
    on_step=None,             # optional callback: (step, q, qdot_des, qdot_safe, solve_ms)
    verbose_every: int | None = 100,
):
    """Run the OSCBF loop against any sim/real env.

    Returns a dict of simple timing/loop stats.
    """
    step = 0
    loop_dts = []
    solve_dts = []

    print(f"[loop] starting  dt={dt} ({1/dt:.0f} Hz target)  "
          f"is_real={is_real}  max_steps={max_steps}")

    try:
        while max_steps is None or step < max_steps:
            t0 = time.perf_counter()

            q = np.asarray(env.get_joint_state(), float)

            # Layer 1: nominal "brain"
            qdot_des = np.asarray(compute_nominal(q), float)

            # Layer 2: OSCBF safety filter (timed)
            ts = time.perf_counter()
            qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)
            solve_ms = (time.perf_counter() - ts) * 1e3

            # Layer 3: execute
            env.apply_control(qdot_safe)

            # sim advances its own clock; reality does not
            if not is_real:
                env.step()

            if on_step is not None:
                on_step(step, q, qdot_des, qdot_safe, solve_ms)

            loop_ms = (time.perf_counter() - t0) * 1e3
            loop_dts.append(loop_ms)
            solve_dts.append(solve_ms)

            if verbose_every and step % verbose_every == 0:
                defl = float(np.linalg.norm(qdot_safe - qdot_des))
                print(f"  step {step:5d}  solve {solve_ms:5.2f} ms  "
                      f"loop {loop_ms:5.2f} ms  |qdot_safe-qdot_des|={defl:.4f}")

            # Real-time pacing on hardware
            if rate_limit:
                elapsed = time.perf_counter() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            step += 1

    except KeyboardInterrupt:
        print("\n[loop] KeyboardInterrupt - stopping.")
    finally:
        # On hardware, freeze the arm in place (never drop). Sim envs may not
        # have hold(); guard for it.
        if is_real and hasattr(env, "hold"):
            try:
                env.hold()
            except Exception as e:
                print(f"[loop] hold-on-exit failed: {e}")

    loop_dts = np.asarray(loop_dts) if loop_dts else np.array([0.0])
    solve_dts = np.asarray(solve_dts) if solve_dts else np.array([0.0])
    stats = {
        "steps": step,
        "loop_ms_median": float(np.median(loop_dts)),
        "loop_ms_p95": float(np.percentile(loop_dts, 95)),
        "loop_ms_max": float(loop_dts.max()),
        "solve_ms_median": float(np.median(solve_dts)),
        "achieved_hz_median": float(1000.0 / max(np.median(loop_dts), 1e-6)),
    }
    print(f"[loop] done. {stats['steps']} steps, "
          f"median loop {stats['loop_ms_median']:.2f} ms "
          f"(~{stats['achieved_hz_median']:.0f} Hz), "
          f"median solve {stats['solve_ms_median']:.2f} ms")
    return stats


# ----------------------------------------------------------------------------
# Simple nominal "brains" (Layer 1) you can plug into the loop.
# ----------------------------------------------------------------------------

def joint_space_p_controller(q_target, kp=1.0, qdot_clip=None):
    """Return a compute_nominal that drives q toward q_target in joint space.

    qdot_des = kp * (q_target - q), optionally clipped. This is the SIMPLEST
    nominal controller: no EE kinematics, no OSC. Ideal for the first hardware
    closed-loop test - 'move from here to a target joint pose, OSCBF keeps it
    safe (joint limits, workspace, self-collision)'.
    """
    q_target = np.asarray(q_target, float)

    def compute_nominal(q):
        q = np.asarray(q, float)
        qdot = kp * (q_target - q)
        if qdot_clip is not None:
            qdot = np.clip(qdot, -qdot_clip, qdot_clip)
        return qdot

    return compute_nominal


def zero_controller():
    """Return a compute_nominal that always asks for zero velocity (hold).

    Useful as a sanity test: with OSCBF in the loop and zero desired velocity,
    the arm should simply hold position. Confirms the loop runs end-to-end
    without commanding motion.
    """
    def compute_nominal(q):
        return np.zeros(np.asarray(q, float).shape)

    return compute_nominal
