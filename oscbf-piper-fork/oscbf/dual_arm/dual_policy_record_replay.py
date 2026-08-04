"""Record the v3 dual-arm policy in PyBullet, then replay the saved motion on
the real rig.

Two-phase alternative to live closed-loop deployment (dual_policy_deploy.py):
the policy only ever runs in SIM; hardware executes a pre-recorded, visually
reviewed, CBF-verified trajectory. The policy's unpredictability never touches
the real arms.

    # 1. Record (watch it in the PyBullet GUI; --from-real starts the sim at
    #    the real arms' current poses, read-only, no enable):
    python -m oscbf.dual_arm.dual_policy_record_replay record \
        --target-pos 0.325 -0.175 0.35 --from-real --out traj_v3.npz

    # 2. Preview the replay in PyBullet before any hardware touches it
    #    (--from-real starts the sim at the real arms' current poses so the
    #    ease-to-start leg is previewed too; read-only, no enable):
    python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz \
        --mode sim --from-real

    # 3. Replay on hardware (reality ladder, same gating as everywhere else):
    python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode dry
    python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode live

Replay = ease to the trajectory's start pose (gated, filtered), then track the
recorded q_ref(t) with a P + feedforward bridge, with the SAME dual CBF filter
(90% joint envelope, inter-arm barrier) recomputed live as a backstop. The
recorded motion already respected that filter in sim, so replay deflections
should stay near zero - a large deflection means reality has diverged from the
recording (obstruction, wrong start pose) and the clamps contain it.

--mode sim runs that exact replay loop (same CBF, same K_TRACK bridge, same
ease-to-start, same envelope skip) against PyBullet instead of CAN, so you can
watch the motion before committing hardware to it. CAVEAT: the preview sees only
kinematics/geometry. It CANNOT catch a firmware encoder-zero mismatch - if a
joint's zero was re-set after the recording was made, the recording's angles for
that joint are in a dead frame and the preview will still look correct. Re-record
after any joint re-zero; a clean preview does not clear that.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_config import DualPiperFullConfig
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF
from oscbf.dual_arm.dual_policy_deploy import (
    CONTROL_DT,
    POLICY_DT,
    K_BRIDGE,
    DEFAULT_CHECKPOINT,
    DualPolicyObsBuilder,
    DualReachPolicy,
    ManualTargetSource,
    Q_DEFAULT_LEFT,
    Q_DEFAULT_RIGHT,
    dual_check_health,
)
from oscbf.robot_ops.safety import SafeSession, gated_enable
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)
from oscbf.robot_ops import config as ops_config
from oscbf.dual_arm.filter_diag import FilterDiagnostics, GROUP_CODE, GROUP_NAMES
from oscbf.dual_arm.abort_gate import TrackingAbortGate, add_abort_gate_args
from oscbf.dual_arm.run_log import RunLogger

JOINT_LIMIT_FACTOR = 0.9   # record AND replay under the training-matched envelope
ALPHA_GAIN = 15.0          # default restored 2026-07-27 (see --alpha-gain).
# B6 lowered this to 4.0, but that was validated only with run_dual_filtered's
# RANDOM brain (collision-barrier regime). The v3 policy runs joint-limit-bound
# ~79% of steps, which that test never exercised, so 4.0 is unvalidated HERE.
# Overridable per-run for A/B testing.
K_TRACK = 3.0              # replay tracking gain: qdot = K*(q_ref - q) + qdot_ff
EASE_KP = 0.8              # gain for the ease-to-start phase
EASE_TOL = 0.05            # rad, max per-joint error to accept start pose
EASE_TIMEOUT_S = 30.0


def _build_cbf(left_robot, right_robot, base_sep: float, qdot_max: float,
               alpha_gain: float = ALPHA_GAIN):
    off_l = (0.0, +base_sep / 2.0, 0.0)
    off_r = (0.0, -base_sep / 2.0, 0.0)
    # (B5) physical per-arm clamps apply in sim too — a recording that drives
    # LEFT j6 past its clamp would be unreplayable on the real rig.
    cfg = DualPiperFullConfig(
        left_robot, right_robot,
        base_offset_left=off_l, base_offset_right=off_r,
        alpha_gain=alpha_gain, qdot_max=qdot_max,
        joint_limit_factor=JOINT_LIMIT_FACTOR,
        joint_limits_left=ops_config.arm_joint_limits(left_robot, "left",
                                                      verbose=True),
        joint_limits_right=ops_config.arm_joint_limits(right_robot, "right"),
    )
    return CBF.from_config(cfg), off_l, off_r, cfg


def _read_real_poses(can_left: str, can_right: str) -> tuple[np.ndarray, np.ndarray]:
    """Read both arms' joint positions over CAN. READ-ONLY: no enable, no motion."""
    from piper_control import piper_interface

    from oscbf.robot_ops.telemetry import read_joint_positions_settled

    poses = []
    for port in (can_left, can_right):
        r = piper_interface.PiperInterface(can_port=port)
        # Settled read, NOT a bare warm-up loop: get_joint_positions() is a
        # cached accessor, so spinning on it without sleeping returns the same
        # unpopulated struct. An all-zeros or partial-frame seed starts the sim
        # outside the joint envelope and costs ~12% of the recording
        # (VERIFICATION_findings.md, A1).
        poses.append(read_joint_positions_settled(r, port=port))
        print(f"[record] {port} current q = {np.round(poses[-1], 4)} (read-only)")
    return poses[0], poses[1]


# ════════════════════════════════════════════════════════════════════════════
# record: policy runs in PyBullet only
# ════════════════════════════════════════════════════════════════════════════


def cmd_record(args) -> int:
    target = np.asarray(args.target_pos, float)
    policy = DualReachPolicy(args.policy)

    if args.from_real:
        apply_to_args(args)   # CAN only touched on this branch
        q_init_left, q_init_right = _read_real_poses(args.can_left, args.can_right)
    else:
        q_init_left, q_init_right = Q_DEFAULT_LEFT.copy(), Q_DEFAULT_RIGHT.copy()

    left_robot = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed 2026-07-21) — use the mirrored collision spheres.
    right_robot = load_piper(with_collision=True, zed_mirrored=True)
    cbf, off_l, off_r, cfg = _build_cbf(left_robot, right_robot,
                                        args.base_sep, args.qdot_max,
                                        args.alpha_gain)
    safety_filter = jax.jit(cbf.safety_filter)

    obs_builder = DualPolicyObsBuilder(left_robot, right_robot,
                                       offset_left=off_l, offset_right=off_r)
    target_source = ManualTargetSource(target)

    env = make_dual_env("sim", dt=CONTROL_DT, qdot_max=args.qdot_max,
                        gui=not args.no_gui,
                        offset_left=off_l, offset_right=off_r,
                        q_init_left=tuple(q_init_left),
                        q_init_right=tuple(q_init_right))
    # target marker in the GUI
    vis = env.p.createVisualShape(shapeType=env.p.GEOM_SPHERE, radius=0.02,
                                  rgbaColor=[0.1, 0.8, 0.1, 0.8])
    env.p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                          basePosition=target.tolist())

    diag = FilterDiagnostics(cbf, cfg, args.qdot_max)
    runlog = RunLogger(bool(args.log))
    n_steps = int(args.duration / CONTROL_DT)
    # --policy-hz slows the POLICY only; CONTROL_DT (CBF + command) is untouched.
    policy_dt = 1.0 / float(args.policy_hz)
    policy_every = max(1, int(round(policy_dt / CONTROL_DT)))
    dv_max = args.accel_max * CONTROL_DT if args.accel_max > 0 else None
    ema = float(np.clip(args.ema, 0.01, 1.0))

    q_log = np.zeros((n_steps, 2 * N_DOF))
    qdot_cmd_log = np.zeros((n_steps, 2 * N_DOF))

    q_prev = env.get_joint_state()
    q_des = q_prev.copy()
    prev_cmd = np.zeros(2 * N_DOF)
    in_range_since: int | None = None
    winding_down = False
    n_recorded = n_steps

    print(f"[rates] policy {args.policy_hz:.1f} Hz (every {policy_every} control "
          f"ticks) | control {1/CONTROL_DT:.0f} Hz | qdot_max {args.qdot_max}")
    print(f"[record] {n_steps} steps, target={target.tolist()}")
    print(f"[record] smoothing: accel_max={args.accel_max} rad/s^2, "
          f"target EMA={ema}, stop_dist={args.stop_dist} m")
    for i in range(n_steps):
        t_loop = time.perf_counter()
        q = env.get_joint_state()
        qdot = (q - q_prev) / CONTROL_DT
        q_prev = q.copy()

        if not winding_down and i % policy_every == 0:
            obs = obs_builder.build(q[:N_DOF], q[N_DOF:], qdot[:N_DOF], qdot[N_DOF:],
                                    target_source)
            a = policy(obs)
            obs_builder.last_action = a.copy()
            # EMA on the position target: damps the policy's bang-bang
            # limit cycle without touching what the policy OBSERVES.
            q_des = ema * policy.to_q_des(a) + (1.0 - ema) * q_des

        qdot_des = (np.zeros(2 * N_DOF) if winding_down
                    else K_BRIDGE * (q_des - q))
        qdot_safe = np.asarray(safety_filter(jnp.asarray(q), jnp.asarray(qdot_des)))
        d = diag.step(q, qdot_des, qdot_safe)

        # (H7) slew-rate clamp on the EXECUTED command - continuous velocity
        # by construction, same pattern as run_filtered_smooth/runners.py.
        if dv_max is not None:
            dv = np.clip(qdot_safe - prev_cmd, -dv_max, dv_max)
            qdot_cmd = prev_cmd + dv
        else:
            qdot_cmd = qdot_safe
        prev_cmd = qdot_cmd

        q_log[i] = q
        qdot_cmd_log[i] = qdot_cmd
        env.apply_control(qdot_cmd)
        env.step()

        ee = np.asarray(right_robot.joint_to_world_transforms(
            jnp.asarray(q[N_DOF:]))[-1][:3, 3]) + np.asarray(off_r)
        dist = float(np.linalg.norm(target - ee))

        runlog.add(i * CONTROL_DT, q, q_des, qdot_des, qdot_safe, d, dist,
                   (time.perf_counter() - t_loop) * 1e3,
                   action=obs_builder.last_action)

        # stop-at-convergence: once in range for 1 s, ramp to rest and cut
        if args.stop_dist > 0 and not winding_down:
            if dist < args.stop_dist:
                if in_range_since is None:
                    in_range_since = i
                elif (i - in_range_since) * CONTROL_DT >= 1.0:
                    print(f"  [{i*CONTROL_DT:5.1f}s] converged "
                          f"(dist={dist:.3f} m for 1 s) - ramping to rest")
                    winding_down = True
            else:
                in_range_since = None
        if winding_down and np.abs(qdot_cmd).max() < 1e-3:
            n_recorded = i + 1
            break

        if i % 300 == 0:
            print(f"  [{i*CONTROL_DT:5.1f}s] right-EE dist to target = {dist:.4f} m"
                  f"  sat={d.sat_norm:.3f} barrier={d.barrier_norm:.3f}"
                  + (f"  [{', '.join(d.active_groups)}]" if d.active_groups else "")
                  + f"  loop={(time.perf_counter()-t_loop)*1e3:.1f}ms")
        if not args.no_gui:
            time.sleep(CONTROL_DT)

    env.hold()
    q_log = q_log[:n_recorded]
    qdot_cmd_log = qdot_cmd_log[:n_recorded]
    ee = np.asarray(right_robot.joint_to_world_transforms(
        jnp.asarray(q_log[-1, N_DOF:]))[-1][:3, 3]) + np.asarray(off_r)
    final_dist = float(np.linalg.norm(target - ee))
    print(f"[record] final right-EE dist to target: {final_dist:.4f} m "
          f"({n_recorded} steps kept)")
    print(diag.summary())

    if runlog:
        runlog.save(args.log, policy_hz=float(args.policy_hz), ema=float(ema),
                    accel_max=float(args.accel_max),
                    control_hz=float(1.0 / CONTROL_DT),
                    qdot_max=float(args.qdot_max), target_pos=target,
                    alpha_gain=float(args.alpha_gain),
                    joint_limit_factor=float(JOINT_LIMIT_FACTOR),
                    mode="record-sim", loop="closed")

    np.savez(args.out,
             q_ref=q_log, qdot_ff=qdot_cmd_log, dt=CONTROL_DT,
             target_pos=target, base_sep=args.base_sep,
             qdot_max=args.qdot_max, joint_limit_factor=JOINT_LIMIT_FACTOR,
             policy_path=str(args.policy), final_dist=final_dist,
             # Recordings already bake dt; the policy rate belongs beside it —
             # the same trajectory recorded at 30 vs 10 Hz is a different motion.
             policy_hz=float(args.policy_hz),
             ema=float(ema), accel_max=float(args.accel_max),
             recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[record] wrote {args.out} ({n_recorded} steps, "
          f"{n_recorded*CONTROL_DT:.1f} s). Review the motion above, then:")
    print(f"    python -m oscbf.dual_arm.dual_policy_record_replay replay "
          f"{args.out} --mode dry")
    return 0


# ════════════════════════════════════════════════════════════════════════════
# replay: hardware tracks the recording; policy not involved
# ════════════════════════════════════════════════════════════════════════════


def _ease_to_start(env, safety_filter, q_start, qdot_max) -> bool:
    """Filtered P-move to the trajectory's start pose. Returns True on arrival."""
    step = getattr(env, "step", None)   # sim needs stepping; the real env does not
    max_err0 = float(np.max(np.abs(q_start - env.get_joint_state())))
    timeout = max(EASE_TIMEOUT_S, 3.0 * max_err0 / qdot_max)
    print(f"[replay] easing to trajectory start pose (tol {EASE_TOL} rad/joint, "
          f"max err {max_err0:.2f} rad, timeout {timeout:.0f} s)...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        t0 = time.perf_counter()
        q = env.get_joint_state()
        err = q_start - q
        if np.max(np.abs(err)) < EASE_TOL:
            print(f"[replay] at start pose (max err {np.max(np.abs(err)):.3f} rad).")
            return True
        qdot_des = np.clip(EASE_KP * err, -qdot_max, qdot_max)
        qdot_safe = np.asarray(safety_filter(jnp.asarray(q), jnp.asarray(qdot_des)))
        env.apply_control(qdot_safe)
        if step is not None:
            step()
        sleep = CONTROL_DT - (time.perf_counter() - t0)
        if sleep > 0:
            time.sleep(sleep)
    err = np.max(np.abs(q_start - env.get_joint_state()))
    print(f"[replay] ease-to-start TIMED OUT (max err {err:.3f} rad). Holding.")
    env.hold()
    return False


def cmd_replay(args) -> int:
    data = np.load(args.traj, allow_pickle=False)
    q_ref = np.asarray(data["q_ref"])          # (T, 12)
    qdot_ff = np.asarray(data["qdot_ff"])      # (T, 12)
    dt = float(data["dt"])
    base_sep = float(data["base_sep"])
    rec_qdot_max = float(data["qdot_max"])
    rec_factor = float(data["joint_limit_factor"])
    print(f"[replay] {args.traj}: {q_ref.shape[0]} steps @ {1/dt:.0f} Hz, "
          f"recorded {data['recorded_at']}, final sim EE dist "
          f"{float(data['final_dist']):.3f} m, base_sep {base_sep} m")
    # Older recordings predate these fields; absence is not an error.
    _meta = [f"{k}={float(data[k]):g}" for k in ("policy_hz", "ema", "accel_max")
             if k in data.files]
    if _meta:
        print(f"[replay] recorded with: {', '.join(_meta)}")

    qdot_max = min(args.qdot_max, rec_qdot_max)
    left_robot = load_piper(with_collision=True)
    # Mirrored right-arm bracket, same as the record path above.
    right_robot = load_piper(with_collision=True, zed_mirrored=True)
    cbf, _, _, cfg = _build_cbf(left_robot, right_robot, base_sep, qdot_max,
                                args.alpha_gain)
    safety_filter = jax.jit(cbf.safety_filter)

    # A --from-real recording can START outside the joint-limit envelope (e.g.
    # arms parked at all-zeros: j2/j3's envelope excludes 0). In sim the filter
    # pushes the joints inside during the first moments - that transient is in
    # the recording, but its first poses are unreachable targets under the same
    # filter on hardware (this is exactly how the first replay attempt timed
    # out). Skip to the first pose that is strictly inside the envelope.
    lo = np.asarray(left_robot.joint_lower_limits)
    hi = np.asarray(left_robot.joint_upper_limits)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * rec_factor
    lo_env = np.concatenate([mid - half, mid - half]) + 0.02
    hi_env = np.concatenate([mid + half, mid + half]) - 0.02
    inside = np.all((q_ref >= lo_env) & (q_ref <= hi_env), axis=1)
    if not inside.any():
        print("[replay] ERROR: no pose in this recording is inside the "
              f"{rec_factor:.0%} joint envelope - re-record from a valid pose.")
        return 1
    start_idx = int(np.argmax(inside))
    if start_idx > 0:
        print(f"[replay] first {start_idx} steps ({start_idx*dt:.1f} s) start "
              "outside the joint envelope (filter-correction transient from "
              "the sim init) - skipping to the first in-envelope pose.")
        q_ref = q_ref[start_idx:]
        qdot_ff = qdot_ff[start_idx:]

    is_sim = args.mode == "sim"
    if not is_sim or args.from_real:
        apply_to_args(args)   # a pure-sim preview needs no CAN at all
    if is_sim:
        # Preview: same trajectory, same filter, PyBullet instead of CAN.
        # --from-real starts the twin where the arms actually are (read-only),
        # so the ease-to-start leg is previewed as it would really run.
        if args.from_real:
            q_init_left, q_init_right = _read_real_poses(args.can_left, args.can_right)
        else:
            q_init_left, q_init_right = q_ref[0, :N_DOF], q_ref[0, N_DOF:]
            print("[replay] sim: starting the twin AT the trajectory start pose "
                  "(--from-real to start where the real arms are instead).")
        off_l = (0.0, +base_sep / 2.0, 0.0)
        off_r = (0.0, -base_sep / 2.0, 0.0)
        env = make_dual_env("sim", dt=dt, qdot_max=qdot_max, gui=not args.no_gui,
                            offset_left=off_l, offset_right=off_r,
                            q_init_left=tuple(q_init_left),
                            q_init_right=tuple(q_init_right))
        vis = env.p.createVisualShape(shapeType=env.p.GEOM_SPHERE, radius=0.02,
                                      rgbaColor=[0.1, 0.8, 0.1, 0.8])
        env.p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                              basePosition=np.asarray(data["target_pos"]).tolist())
    else:
        env = make_dual_env("real", can_port_left=args.can_left,
                            can_port_right=args.can_right,
                            qdot_max=qdot_max, dt=dt)

    session = SafeSession(env) if args.mode not in ("dry", "sim") else _NullCtx(env)
    with session:
        q0 = env.get_joint_state()
        start_err = np.abs(q_ref[0] - q0)
        print(f"[replay] distance to start pose per joint: {np.round(start_err, 3)}")
        _ = np.asarray(safety_filter(jnp.asarray(q0), jnp.zeros(2 * N_DOF)))  # JIT

        if args.mode == "dry":
            # No enable, no commands: report what the tracking WOULD do from here.
            qdot_des = np.clip(K_TRACK * (q_ref[0] - q0), -qdot_max, qdot_max)
            qdot_safe = np.asarray(safety_filter(jnp.asarray(q0), jnp.asarray(qdot_des)))
            print(f"[replay] dry: first tracking command |qdot_des|="
                  f"{np.linalg.norm(qdot_des):.3f} |qdot_safe|="
                  f"{np.linalg.norm(qdot_safe):.3f}")
            print("[replay] dry: no enable, no motion. Use --mode live to execute.")
            return 0

        if not is_sim and not gated_enable(env, auto_yes=args.yes):
            print("[replay] enable aborted; exiting.")
            return 1

        if args.mode == "hold":
            n = min(500, q_ref.shape[0])
            print(f"[replay] hold: {n} steps of zero-velocity commands...")
            for i in range(n):
                t0 = time.perf_counter()
                env.apply_control(np.zeros(2 * N_DOF))
                if i % 200 == 0:
                    for p in dual_check_health(env):
                        print(f"  health: {p}")
                sleep = dt - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
            return 0

        # live/sim: gated ease to start, then track the recording. The gates are
        # about real arms moving - sim just plays.
        if not is_sim:
            try:
                input("\n*** arms will MOVE to the trajectory start pose. Enter "
                      "(Ctrl-C aborts)... ")
            except (KeyboardInterrupt, EOFError):
                print("\n[replay] aborted; holding.")
                return 1
        if not _ease_to_start(env, safety_filter, q_ref[0], qdot_max):
            return 1
        if hasattr(env, "reset_setpoint"):
            env.reset_setpoint()

        if not is_sim:
            try:
                input(f"\n*** REPLAY will start: {q_ref.shape[0]} steps "
                      f"({q_ref.shape[0]*dt:.0f} s). Enter (Ctrl-C aborts)... ")
            except (KeyboardInterrupt, EOFError):
                print("\n[replay] aborted; holding.")
                env.hold()
                return 1

        step = getattr(env, "step", None)
        diag = FilterDiagnostics(cbf, cfg, qdot_max)
        gate = (TrackingAbortGate(dt, args.abort_track_err, args.abort_window)
                if args.abort_track_err > 0 else None)
        if gate is not None:
            print(f"[replay] abort gate armed: track_err > "
                  f"{gate.threshold} rad sustained {gate.window_s} s -> hold")
        max_barrier = 0.0
        max_track_err = 0.0
        aborted = False
        runlog = RunLogger(bool(args.log))
        target_pos = np.asarray(data["target_pos"]) if "target_pos" in data.files else None
        _ee_fk = jax.jit(lambda qr: right_robot.joint_to_world_transforms(qr)[-1][:3, 3])
        _off_r = np.array([0.0, -base_sep / 2.0, 0.0])
        for i in range(q_ref.shape[0]):
            t0 = time.perf_counter()
            q = env.get_joint_state()
            qdot_des = K_TRACK * (q_ref[i] - q) + qdot_ff[i]
            qdot_safe = np.asarray(safety_filter(jnp.asarray(q), jnp.asarray(qdot_des)))

            # (B3) check BEFORE commanding: if the arm is blocked, the next
            # command is the one that would keep driving into the obstruction.
            if gate is not None:
                info = gate.update(q_ref[i], q)
                if info is not None:
                    info.barrier_state = diag.state_at_abort(q, qdot_des, qdot_safe)
                    env.hold()
                    print(info.report())
                    aborted = True
                    break

            env.apply_control(qdot_safe)
            if step is not None:
                step()

            d = diag.step(q, qdot_des, qdot_safe)
            max_barrier = max(max_barrier, d.barrier_norm)
            if runlog:
                ee = np.asarray(_ee_fk(jnp.asarray(q[N_DOF:]))) + _off_r
                dist_i = (float(np.linalg.norm(target_pos - ee))
                          if target_pos is not None else np.nan)
                # q_ref[i] IS replay's q_des — the controller's target — which
                # is what makes the per-joint envelope plot comparable.
                runlog.add(i * dt, q, q_ref[i], qdot_des, qdot_safe, d, dist_i,
                           (time.perf_counter() - t0) * 1e3, action=None)
            max_track_err = max(max_track_err,
                                float(np.max(np.abs(q_ref[i] - q))))
            if i % 200 == 0:
                track_err = float(np.max(np.abs(q_ref[i] - q)))
                print(f"  [{i*dt:5.1f}s] track_err={track_err:.3f} rad  "
                      f"sat={d.sat_norm:.3f} barrier={d.barrier_norm:.3f}"
                      + (f"  [{', '.join(d.active_groups)}]"
                         if d.active_groups else "")
                      + f"  loop={(time.perf_counter()-t0)*1e3:.1f}ms")
                if not is_sim:
                    for p in dual_check_health(env):
                        print(f"  health: {p}")

            sleep = dt - (time.perf_counter() - t0)
            if sleep > 0:
                time.sleep(sleep)

        q = env.get_joint_state()
        if not aborted:
            print(f"\n[replay] done. final tracking err (max/joint): "
                  f"{np.max(np.abs(q_ref[-1] - q)):.3f} rad, "
                  f"max barrier deflection during replay: {max_barrier:.3f} rad/s")
        print(diag.summary())
        if runlog:
            runlog.save(args.log,
                        policy_hz=float(data["policy_hz"]) if "policy_hz" in data.files else np.nan,
                        ema=float(data["ema"]) if "ema" in data.files else np.nan,
                        control_hz=float(1.0 / dt), qdot_max=float(qdot_max),
                        target_pos=(target_pos if target_pos is not None
                                    else np.full(3, np.nan)),
                        alpha_gain=float(args.alpha_gain),
                        joint_limit_factor=float(JOINT_LIMIT_FACTOR),
                        mode=f"replay-{args.mode}", loop="open")
        if aborted:
            return 1
        if is_sim:
            env.hold()
            print(f"[replay] sim: worst track_err over the run "
                  f"{max_track_err:.3f} rad (a good replay stays near the "
                  f"{EASE_TOL} rad easing tol; a monotonic runaway is the "
                  "failure signature).")
            print("[replay] sim preview only - geometry/kinematics. It does NOT "
                  "verify firmware joint zeros; re-record after any re-zero.")
            if not args.no_gui:
                try:
                    input("\n*** preview finished. Enter to close the GUI... ")
                except (KeyboardInterrupt, EOFError):
                    pass
    return 0


class _NullCtx:
    def __init__(self, env):
        self.env = env

    def __enter__(self):
        return self.env

    def __exit__(self, exc_type, exc, tb):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="run the policy in PyBullet, save the motion")
    pr.add_argument("--policy", default=DEFAULT_CHECKPOINT)
    pr.add_argument("--target-pos", type=float, nargs=3, required=True)
    pr.add_argument("--duration", type=float, default=20.0, help="seconds")
    pr.add_argument("--qdot-max", type=float, default=0.15,
                    help="clamp used in sim AND assumed at replay - keep it at "
                         "the value you intend to run on hardware")
    pr.add_argument("--base-sep", type=float, default=0.32)
    pr.add_argument("--alpha-gain", type=float, default=ALPHA_GAIN,
                    help=f"CBF class-K gain (default {ALPHA_GAIN}). "
                         "Lower = gentler barrier push-back.")
    pr.add_argument("--log", default=None, metavar="FILE.npz",
                    help="per-step trace (EE dist, sat, barrier_defl, limiting "
                         "group, loop ms) for oscillation analysis. Feed to "
                         "tools/plot_deploy_log.py.")
    pr.add_argument("--policy-hz", type=float, default=1.0 / POLICY_DT,
                    help="policy inference rate [Hz] (default 30 = training "
                         "rate). Slows the POLICY only; the CBF+CAN loop stays "
                         "at 100 Hz. Lower rates damp the saturating-target "
                         "limit cycle. Stored in the recording's metadata.")
    pr.add_argument("--from-real", action="store_true",
                    help="start the sim at the real arms' current poses "
                         "(READ-ONLY CAN reads, no enable, no motion)")
    pr.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    pr.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    pr.add_argument("--no-gui", action="store_true")
    pr.add_argument("--out", default="traj_v3.npz")
    pr.add_argument("--accel-max", type=float, default=0.0,
                    help="OPT-IN smoothing: slew-rate clamp on the executed "
                         "velocity [rad/s^2] (H7 mechanism). 0 (default) = off, "
                         "raw policy motion")
    pr.add_argument("--ema", type=float, default=1.0,
                    help="OPT-IN smoothing: EMA on the policy's position target. "
                         "1.0 (default) = raw policy target every tick; lower = "
                         "smoother (e.g. 0.3 damps the limit cycle)")
    pr.add_argument("--stop-dist", type=float, default=0.0,
                    help="OPT-IN: end the recording once the right EE stays "
                         "within this of the target for 1 s [m]. 0 (default) = "
                         "record the full --duration")
    pr.set_defaults(func=cmd_record)

    pp = sub.add_parser("replay", help="track a recorded trajectory on the real rig")
    pp.add_argument("traj", help="npz file from `record`")
    pp.add_argument("--mode", choices=["sim", "dry", "hold", "live"], default="dry",
                    help="sim = PyBullet preview of the replay, no CAN, no enable")
    pp.add_argument("--qdot-max", type=float, default=0.15,
                    help="hardware clamp; capped at the recording's own qdot_max")
    pp.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    pp.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    pp.add_argument("--from-real", action="store_true",
                    help="--mode sim: start the twin at the real arms' current "
                         "poses (READ-ONLY CAN reads, no enable, no motion)")
    pp.add_argument("--no-gui", action="store_true", help="--mode sim: headless")
    pp.add_argument("--yes", action="store_true", help="skip the gated_enable prompt")
    pp.add_argument("--alpha-gain", type=float, default=ALPHA_GAIN,
                    help=f"CBF class-K gain (default {ALPHA_GAIN})")
    pp.add_argument("--log", default=None, metavar="FILE.npz",
                    help="per-step trace, same schema as record/deploy plus "
                         "track_err. Lets open-loop replay be compared "
                         "directly against closed-loop deploy.")
    add_abort_gate_args(pp)
    pp.set_defaults(func=cmd_replay)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
