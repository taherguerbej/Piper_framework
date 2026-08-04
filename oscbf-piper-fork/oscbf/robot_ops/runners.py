"""MOTION module (real backend) / SIM-ONLY (sim backend): the demo runners.

One shared loop; two demos built on it:

  run smooth  - waypoint/OU brain + post-filter accel limit (H7), the
                validated smooth demo (refactor of run_filtered_smooth.py).
  run random  - OU brain, full barrier set, alpha=4h (the v3 demo REBUILT on
                the shared core - supersedes the stale v3 for real use).

Real path, always: preflight -> gated_enable -> optional homing -> SafeSession
loop with periodic check_health -> hold. Ctrl-C anywhere = hold + clean exit.
Enable is never called here (only via safety.gated_enable).
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from oscbf.robot_ops import brains, config
from oscbf.robot_ops.config import BarrierSet
from oscbf.robot_ops.safety import SafeSession, check_health, gated_enable

log = logging.getLogger("robot_ops.runners")


def _build_env(backend: str, qdot_max: float, dt: float, gui: bool, can_port: str | None = None):
    from oscbf.sim_to_real.env_factory import make_env

    if backend == "sim":
        return make_env("sim", qdot_max=qdot_max, dt=dt, gui=gui)
    return make_env("real", can_port=can_port, qdot_max=qdot_max, dt=dt)


def _prepare_real(env, args) -> bool:
    """Gated enable (+ optional homing). Returns False if the operator aborted."""
    if not gated_enable(env, auto_yes=args.yes):
        return False

    if args.home_first:
        from oscbf.core.manipulator import load_piper
        from oscbf.robot_ops.barriers import build_homing_cbf
        from oscbf.robot_ops.homing import HOME_POSE_OPEN, go_home

        robot = load_piper(with_collision=True)
        cbf_home = build_homing_cbf(robot, args.qdot_max,
                                    warmup_q=HOME_POSE_OPEN)
        try:
            input("\n*** ease to HOME first. Enter to proceed "
                  "(Ctrl-C skips)... ")
        except (KeyboardInterrupt, EOFError):
            print("\n[run] homing skipped.")
            return True
        go_home(env, cbf_home, dt=args.dt, qdot_max=args.qdot_max,
                is_real=True)
    return True


def _loop(env, cbf, brain, args, is_real: bool,
          accel_max: float | None) -> dict:
    """The one filtered control loop (both demos, both backends).

    Layers per tick: brain -> filter -> optional slew clamp -> execute.
    `qdot_des` is the brain's nominal (pre-filter) output, `qdot_safe` is the
    CBF's output (post-filter, pre-slew), `qdot_cmd` is what's actually
    executed (post-slew). Reported separately below: CBF deflection
    (qdot_safe - qdot_des, the barrier's own intervention) and accel-limiter
    clip (qdot_cmd - qdot_safe, the H7 slew clamp's intervention) — a single
    combined |qdot_cmd - qdot_des| number couldn't tell you which layer was
    doing the work. Returns a stats dict; writes --log npz compatible with
    plot_filter_actions.py (keys qdot_des/qdot_safe/q_meas/q_setpoint/dt;
    the npz's `qdot_safe` is qdot_cmd, the actually-commanded value).
    """
    cbf_deflections: list[float] = []
    accel_clips: list[float] = []
    log_des, log_safe, log_qmeas, log_set = [], [], [], []
    prev_safe = np.zeros(6)
    dv_max = None if accel_max is None else accel_max * args.dt
    health_problems: list[str] = []

    print(f"[run] starting  dt={args.dt} ({1/args.dt:.0f} Hz)  "
          f"steps={args.steps}  backend={'real' if is_real else 'sim'}  "
          f"accel_max={accel_max}")
    solve_dts, loop_dts = [], []
    step = 0

    for step in range(args.steps):
        t0 = time.perf_counter()
        q = np.asarray(env.get_joint_state(), float)
        qdot_des = np.asarray(brain(q), float)

        ts = time.perf_counter()
        qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)
        solve_dts.append((time.perf_counter() - ts) * 1e3)
        cbf_deflections.append(float(np.linalg.norm(qdot_safe - qdot_des)))

        qdot_cmd = qdot_safe
        if dv_max is not None:  # (H7) slew clamp on the EXECUTED command
            dv = np.clip(qdot_safe - prev_safe, -dv_max, dv_max)
            qdot_cmd = prev_safe + dv
            prev_safe = qdot_cmd
        accel_clips.append(float(np.linalg.norm(qdot_cmd - qdot_safe)))

        env.apply_control(qdot_cmd)
        if not is_real:
            env.step()

        if args.log:
            log_des.append(qdot_des.copy())
            log_safe.append(qdot_cmd.copy())
            log_qmeas.append(q.copy())
            sp = getattr(env, "_q_setpoint", None)
            log_set.append(np.asarray(sp, float).copy() if sp is not None
                           else q.copy())

        if is_real and step and step % config.HEALTH_CHECK_EVERY == 0:
            health_problems = check_health(env)
            for problem in health_problems:
                print(f"[run] HEALTH step {step}: {problem}")
            if any("COLLISION" in p or "control mode" in p
                   for p in health_problems):
                print("[run] stopping on health problem; holding.")
                break

        loop_ms = (time.perf_counter() - t0) * 1e3
        loop_dts.append(loop_ms)
        if step % max(1, args.steps // 10) == 0:
            print(f"  step {step:5d}  solve {solve_dts[-1]:5.2f} ms  "
                  f"cbf_defl={cbf_deflections[-1]:.4f}  "
                  f"accel_clip={accel_clips[-1]:.4f}")

        if is_real:  # real-time pacing; sim runs as fast as it can
            elapsed = time.perf_counter() - t0
            if elapsed < args.dt:
                time.sleep(args.dt - elapsed)

    if args.log:
        np.savez(args.log,
                 qdot_des=np.array(log_des), qdot_safe=np.array(log_safe),
                 q_meas=np.array(log_qmeas), q_setpoint=np.array(log_set),
                 dt=args.dt)
        print(f"[run] wrote {args.log} ({len(log_des)} steps)")

    cbf_d = np.asarray(cbf_deflections) if cbf_deflections else np.array([0.0])
    accel_d = np.asarray(accel_clips) if accel_clips else np.array([0.0])
    stats = {
        "steps": int(step + 1),
        "cbf_deflection_median": float(np.median(cbf_d)),
        "cbf_deflection_p95": float(np.percentile(cbf_d, 95)),
        "cbf_deflection_max": float(cbf_d.max()),
        "cbf_active_pct": float((cbf_d > 0.01).mean() * 100),
        "accel_clip_median": float(np.median(accel_d)),
        "accel_clip_p95": float(np.percentile(accel_d, 95)),
        "accel_clip_max": float(accel_d.max()),
        "accel_clip_active_pct": float((accel_d > 0.01).mean() * 100),
        "solve_ms_median": float(np.median(solve_dts)) if solve_dts else 0.0,
        "loop_ms_median": float(np.median(loop_dts)) if loop_dts else 0.0,
        "health_problems": health_problems,
    }
    print("\n=== filter intervention report ===")
    print(f"  steps:                        {stats['steps']}")
    print(f"  CBF active (>0.01):           {stats['cbf_active_pct']:.1f}% of steps  "
          f"(qdot_safe - qdot_des, the barrier's own intervention)")
    print(f"  CBF deflection median/p95/max: "
          f"{stats['cbf_deflection_median']:.4f} / "
          f"{stats['cbf_deflection_p95']:.4f} / "
          f"{stats['cbf_deflection_max']:.4f} rad/s")
    if accel_max is not None:
        print(f"  accel-limiter active (>0.01): {stats['accel_clip_active_pct']:.1f}% of steps  "
              f"(qdot_cmd - qdot_safe, the H7 slew clamp)")
        print(f"  accel clip median/p95/max:    "
              f"{stats['accel_clip_median']:.4f} / "
              f"{stats['accel_clip_p95']:.4f} / "
              f"{stats['accel_clip_max']:.4f} rad/s")
    print(f"  median solve:          {stats['solve_ms_median']:.2f} ms")
    print(f"  final q:               {np.round(env.get_joint_state(), 3).tolist()}")
    return stats


def _run_demo(args, barriers: BarrierSet, brain_factory) -> int:
    """Shared scaffolding for both demos. Returns a process exit code."""
    is_real = args.backend == "real"

    if is_real:
        from oscbf.robot_ops.preflight import run_preflight

        report = run_preflight(args.can_port)
        print(report.summary())
        if not report.ok:
            print("[run] preflight failed; not proceeding.")
            return 1

    print(f"[run] building OSCBF (alpha={barriers.alpha_gain}h, "
          f"objective={barriers.objective})... first JIT takes a moment")
    from oscbf.core.manipulator import load_piper
    from oscbf.robot_ops.barriers import build_full_cbf
    from oscbf.robot_ops.homing import HOME_POSE_OPEN

    robot = load_piper(with_collision=True)
    cbf = build_full_cbf(robot, barriers, args.qdot_max,
                         warmup_q=HOME_POSE_OPEN)

    env = _build_env(args.backend, args.qdot_max, args.dt,
                     gui=not args.no_gui, can_port=args.can_port)
    brain = brain_factory(robot)

    if is_real:
        if not _prepare_real(env, args):
            return 1
        try:
            input("\n*** filtered motion will start. Enter to proceed "
                  "(Ctrl-C aborts)... ")
        except (KeyboardInterrupt, EOFError):
            print("\n[run] aborted; holding.")
            env.hold()
            return 1
        with SafeSession(env):
            _loop(env, cbf, brain, args, is_real=True,
                  accel_max=getattr(args, "accel_max", None))
        return 0

    # sim: no SafeSession needed (nothing to drop), keep it simple
    _loop(env, cbf, brain, args, is_real=False,
          accel_max=getattr(args, "accel_max", None))
    return 0


# --------------------------------------------------------------- entry points
def run_smooth(args: argparse.Namespace) -> int:
    """The validated smooth demo: min-jerk waypoints (or OU) + accel limit."""
    def brain_factory(robot):
        if args.brain == "ou":
            return brains.ou_random_policy(
                sigma=args.sigma, theta=1.0, dt=args.dt,
                qdot_clip=args.qdot_max, seed=args.seed)
        return brains.waypoint_minjerk_policy(
            np.asarray(robot.joint_lower_limits),
            np.asarray(robot.joint_upper_limits),
            dt=args.dt, qdot_clip=args.qdot_max,
            seg_time=args.seg_time, seed=args.seed)

    barriers = config.SMOOTH_BARRIERS
    return _run_demo(args, barriers, brain_factory)


def run_random(args: argparse.Namespace) -> int:
    """The v3 random demo rebuilt on the shared core (OU brain, alpha=4h)."""
    def brain_factory(robot):
        return brains.ou_random_policy(
            sigma=args.sigma, theta=0.6, dt=args.dt,
            qdot_clip=args.qdot_max, seed=args.seed)

    import dataclasses

    barriers = dataclasses.replace(config.RANDOM_BARRIERS,
                                   objective=args.objective)
    return _run_demo(args, barriers, brain_factory)
