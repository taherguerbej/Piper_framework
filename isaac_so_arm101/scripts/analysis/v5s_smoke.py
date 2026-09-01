"""STAGE 3 / v5-S — the two pre-registered smoke checks, run BEFORE any training.

Both checks exist because a silent failure in either would make the headline gate
meaningless while still producing a plausible-looking number.

CHECK 1 -- SIGN / DIRECTION CONSISTENCY
    The reward and the gate must agree about which configurations count as "aligned".
    If they disagree, a policy can score well on reward while failing the gate, and the
    failure is invisible: the training curve looks fine and the acceptance run does not.

    The check places the target at KNOWN bearings in the optical frame -- dead ahead,
    just inside and just outside the 55 deg cone, 90 deg to the side, 90 deg below, and
    directly behind the camera -- and prints, for each:

      * `theta` from `camera_target_geometry` (what BOTH reward terms consume)
      * `camera_align_coarse` and `camera_align_fine`
      * `left_camera_pointing_cone`, an INDEPENDENT implementation of the same geometry
        that lives in `dual_piper_teacher_obs.py` and is what v3 and the contract test
        pin. It builds `forward_w = R e_z` and dots it with the unit ray; the shared
        geometry instead rotates the ray into the optical frame and reads `p_cam[2]`.
        Same number, different arithmetic -- so agreement is evidence, not a tautology.
      * the gate's in-view flag, `cos_angle > cos(55 deg)`

    and asserts that the in-view set is exactly the `theta < 55 deg` superlevel set of
    `align_coarse`, i.e. that the reward's ordering and the gate's threshold cannot
    disagree about any configuration.

CHECK 2 -- THE STATIC RIGHT ARM IS ACTUALLY STATIC
    The headline gate is `in_view(moving right arm) / in_view(static right arm)`. If the
    denominator's arm is not static the ratio compares two moving conditions and means
    nothing. With `set_motion(False)` + `reseed()` this rolls the env forward and reports
    the drift of BOTH:

      * the COMMAND `q_cmd` -- must be EXACTLY zero, it is the quantity `set_motion`
        controls;
      * the MEASURED joint positions -- physical settling of a PD-driven arm that was
        teleported to its anchor at reset, so not exactly zero, reported against the same
        measurement under the MOVING condition for scale.

Run::

    .venv/bin/python -u scripts/analysis/v5s_smoke.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--static-steps", type=int, default=150,
                    help="SETTLE_STEPS (90) + a 60-step (2 s) measurement window")
parser.add_argument("--outdir", default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (  # noqa: E402
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.dual_piper_v5s_env_cfg import (  # noqa: E402
    DualPiperV5SEnvCfg,
    RIGHT_MAX_STEP_RAD,
)
from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import (  # noqa: E402
    POINTING_CONE_HALF_FOV_DEG as HALF_FOV_DEG,
    ZED_HALF_FOV_H_DEG,
    ZED_HALF_FOV_V_DEG,
    _optical_frame_world_pose,
)

CAM = dict(
    body_name="left_link6",
    offset_pos=ZED_OPTICAL_OFFSET_POS,
    offset_quat=ZED_OPTICAL_OFFSET_QUAT,
    command_name="right_ee_pose",
)
COS_FOV = math.cos(math.radians(HALF_FOV_DEG))

#: **3 s at 30 Hz = 5.1 time constants.** STAGE 3c (`HANDOFF_stage3c_v5s_residual_2026-08-28.md`)
#: measured what this has to clear: an overdamped implicit PD settles on `tau = k_d/k_p`,
#: and the right arm's slowest joint is `right_joint3` at 70/120 = **0.583 s**, which also
#: carries the largest gravity sag after the reset teleport (0.0531 rad). A window opened
#: at t = 1 s = 1.71 tau still contains ~17% of that transient and reads as ~9e-03 rad of
#: "drift" -- predicted by `A*(e^(-1/tau) - e^(-3/tau))` to within 3.0%, and reproduced in
#: a bare sim with self-collisions OFF, so it is settling and not motion.
#:
#: 2.30 s is the arithmetic minimum for a median below the 1e-3 bar; 3 s is that with
#: margin, and is the value Stage 3c measured (median 2.96e-04 at [3 s, 5 s]).
#:
#: `eval_v5r.py`'s `after_1s` convention is NOT the right precedent: it was sized for spawn
#: CONTACT IMPULSES, which clear in a few steps, not for a PD settling tail.
#:
#: **`scripts/rsl_rl/eval_v5s.py` MUST use the same value** -- the gate and this check
#: measure different things otherwise. It imports this constant rather than copying it.
SETTLE_STEPS = 90

#: `DUAL_PIPER_CFG`'s `ImplicitActuatorCfg.effort_limit_sim`, both arms.
EFFORT_LIMIT_NM = 25.0

#: (label, unit direction in the OPTICAL frame, expected angle in deg).
#: ROS optical convention: +Z forward, +X right, +Y DOWN.
def _d(theta_deg: float, axis: str) -> tuple[float, float, float]:
    t = math.radians(theta_deg)
    if axis == "h":
        return (math.sin(t), 0.0, math.cos(t))
    return (0.0, math.sin(t), math.cos(t))


CONFIGS = [
    ("dead_ahead",              _d(0.0, "h"),   0.0),
    ("h_30deg_side",            _d(30.0, "h"),  30.0),
    ("v_45deg_down",            _d(45.0, "v"),  45.0),
    ("h_54deg_inside_cone",     _d(54.0, "h"),  54.0),
    ("h_56deg_outside_cone",    _d(56.0, "h"),  56.0),
    ("h_90deg_side",            _d(90.0, "h"),  90.0),
    ("v_90deg_below",           _d(90.0, "v"),  90.0),
    ("h_135deg_behind_side",    _d(135.0, "h"), 135.0),
    ("behind_180deg",           _d(180.0, "h"), 180.0),
]

TARGET_RANGE_M = 0.5


def _place_target(env, direction, dist=TARGET_RANGE_M):
    """Put the commanded target at `dist * direction` in the OPTICAL frame, every env.

    Writes `pose_command_b`, which `UniformPoseCommand.command` returns directly and
    `_update_command` never touches, so the placement survives until the next resample.
    """
    robot = env.scene["robot"]
    opt_pos_w, opt_quat_w = _optical_frame_world_pose(
        env, CAM["body_name"], CAM["offset_pos"], CAM["offset_quat"]
    )
    d = torch.tensor(direction, device=env.device, dtype=opt_pos_w.dtype)
    d = (d / d.norm()).expand(env.num_envs, 3) * dist
    # d is expressed IN the optical frame -> world.
    from isaaclab.utils.math import quat_apply

    p_w = opt_pos_w + quat_apply(opt_quat_w, d)
    p_b = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, p_w)[0]
    env.command_manager.get_term(CAM["command_name"]).pose_command_b[:, :3] = p_b


def check_1_sign_consistency(env) -> dict:
    print("\n" + "=" * 78)
    print("CHECK 1 -- sign / direction consistency: reward vs the eval gate")
    print("=" * 78)
    print(
        f"{'configuration':<24}{'theta':>8}{'cos':>8}{'coarse':>9}{'fine':>8}"
        f"{'cone':>8}{'in_view':>9}{'in_rect':>9}"
    )

    rows, failures = [], []
    for label, direction, want_deg in CONFIGS:
        _place_target(env, direction)
        p_cam, cos_angle, theta = mdp.camera_target_geometry(env, **CAM)
        coarse = mdp.camera_align_coarse(env, **CAM)
        fine = mdp.camera_align_fine(env, **CAM)
        cone = mdp.left_camera_pointing_cone(env, half_fov_deg=HALF_FOV_DEG, **CAM)
        in_view = cos_angle > COS_FOV

        z = p_cam[:, 2].clamp(min=1e-6)
        in_rect = (
            (torch.atan2(p_cam[:, 0].abs(), z) <= math.radians(ZED_HALF_FOV_H_DEG))
            & (torch.atan2(p_cam[:, 1].abs(), z) <= math.radians(ZED_HALF_FOV_V_DEG))
            & (p_cam[:, 2] > 0.0)
        )

        got_deg = float(torch.rad2deg(theta).mean())
        spread = float(torch.rad2deg(theta).max() - torch.rad2deg(theta).min())
        # The cone this run's shared geometry IMPLIES, versus the independent one.
        cone_implied = (cos_angle - COS_FOV).clamp(min=0.0) / (1.0 - COS_FOV)
        cone_gap = float((cone - cone_implied).abs().max())

        row = dict(
            label=label, want_deg=want_deg, theta_deg=got_deg, theta_spread_deg=spread,
            cos_angle=float(cos_angle.mean()), align_coarse=float(coarse.mean()),
            align_fine=float(fine.mean()), cone=float(cone.mean()),
            in_view_frac=float(in_view.float().mean()),
            in_rect_frac=float(in_rect.float().mean()),
            cone_vs_shared_geometry_max_abs_gap=cone_gap,
        )
        rows.append(row)
        print(
            f"{label:<24}{got_deg:>7.2f}°{float(cos_angle.mean()):>8.4f}"
            f"{float(coarse.mean()):>9.4f}{float(fine.mean()):>8.4f}"
            f"{float(cone.mean()):>8.4f}{float(in_view.float().mean()):>9.3f}"
            f"{float(in_rect.float().mean()):>9.3f}"
        )

        if abs(got_deg - want_deg) > 1e-2:
            failures.append(f"{label}: theta {got_deg:.4f}° != requested {want_deg}°")
        if spread > 1e-2:
            failures.append(f"{label}: theta varies {spread:.4f}° across envs")
        if cone_gap > 1e-5:
            failures.append(
                f"{label}: the two INDEPENDENT cone implementations disagree by "
                f"{cone_gap:.3e} -- the reward and the gate do not share a geometry"
            )
        # Sign: align_coarse must equal 1 - theta/pi exactly, and the cone must be
        # non-zero iff inside 55 deg.
        want_coarse = 1.0 - math.radians(want_deg) / math.pi
        if abs(float(coarse.mean()) - want_coarse) > 1e-4:
            failures.append(
                f"{label}: align_coarse {float(coarse.mean()):.6f} != 1-theta/pi "
                f"{want_coarse:.6f} -- wrong sign or wrong convention"
            )
        want_in_view = want_deg < HALF_FOV_DEG
        if bool(in_view.all()) != want_in_view or bool(in_view.any()) != want_in_view:
            failures.append(
                f"{label}: gate says in_view={float(in_view.float().mean())} at "
                f"{want_deg}°, expected {want_in_view}"
            )

    # THE JOINT PROPERTY, stated as one assertion rather than nine: the gate's in-view
    # set must be exactly a SUPERLEVEL SET of the reward. If any configuration the reward
    # scores higher is out of view while a lower-scoring one is in view, a policy can
    # climb the reward while losing the gate.
    in_rows = [r for r in rows if r["in_view_frac"] > 0.5]
    out_rows = [r for r in rows if r["in_view_frac"] <= 0.5]
    if in_rows and out_rows:
        worst_in = min(r["align_coarse"] for r in in_rows)
        best_out = max(r["align_coarse"] for r in out_rows)
        print(
            f"\n  reward/gate ordering: worst align_coarse IN view = {worst_in:.4f}  >  "
            f"best align_coarse OUT of view = {best_out:.4f}"
        )
        if not worst_in > best_out:
            failures.append(
                "the gate's in-view set is NOT a superlevel set of align_coarse: "
                f"worst in-view {worst_in:.6f} <= best out-of-view {best_out:.6f}"
            )

    # The same agreement on NATURAL states -- random postures, random targets, no
    # placement -- so the check is not confined to the nine constructed configurations.
    env.reset()          # resamples the command box; undoes the placements above
    for _ in range(5):
        env.step(torch.zeros(env.num_envs, 6, device=env.device))
    _, cos_nat, _ = mdp.camera_target_geometry(env, **CAM)
    cone_nat = mdp.left_camera_pointing_cone(env, half_fov_deg=HALF_FOV_DEG, **CAM)
    implied = (cos_nat - COS_FOV).clamp(min=0.0) / (1.0 - COS_FOV)
    nat_gap = float((cone_nat - implied).abs().max())
    print(f"  natural states ({env.num_envs} envs): max |cone - cone_from_shared_geometry| "
          f"= {nat_gap:.3e}")
    if nat_gap > 1e-5:
        failures.append(f"natural-state cone disagreement {nat_gap:.3e}")

    passed = not failures
    print(f"\nCHECK 1: {'PASS' if passed else 'FAIL'}")
    for f in failures:
        print(f"  ! {f}")
    return {"passed": passed, "failures": failures, "rows": rows,
            "natural_state_cone_gap": nat_gap}


def _roll(env, right, steps: int, motion: bool, seed: int, left: str = "zero") -> dict:
    """One rollout. `left` selects what the TRAINED arm is told to do:

    * `"zero"`  -- `a = 0`, which under D1 is the ENVELOPE CENTRE, not "hold". An
      untrained arm therefore slews across its whole envelope at the plant's 0.15 rad/s,
      which is a large motion through the shared workspace.
    * `"hold"`  -- `a = q_norm()`, D1's exact hold action, recomputed each step. The
      control that separates "the exogenous arm moves on its own" from "the other arm
      pushes it".
    """
    right.set_motion(motion)
    right.reseed(seed)
    env.reset()
    robot = env.scene["robot"]
    left_term = env.action_manager.get_term("left_arm_action")
    jids = right._joint_ids
    zero = torch.zeros(env.num_envs, 6, device=env.device)

    q_cmd0 = right._q_cmd.clone()
    q_meas0 = robot.data.joint_pos[:, jids].clone()
    cmd_drift, meas_drift, contact = [], [], []
    q_ref, settled_drift, settled_vel, d_min_env = None, [], [], None
    sat_frac, sat_max, sat_given_moving = [], [], []
    for t in range(steps):
        env.step(left_term.q_norm() if left == "hold" else zero)
        q = robot.data.joint_pos[:, jids]
        cmd_drift.append(float((right._q_cmd - q_cmd0).abs().max()))
        meas_drift.append(float((q - q_meas0).abs().max()))
        d_env = _inter_arm_per_env(env)
        contact.append(float(d_env.min()))
        d_min_env = d_env if d_min_env is None else torch.minimum(d_min_env, d_env)
        # SETTLED reference at t = 3 s = 5.1 tau (STAGE 3c). The arm is TELEPORTED to its
        # anchor at reset and then held by an implicit PD, so what follows is a settled
        # gravity SAG (a fixed pose offset) plus an exponential settling TAIL. Neither is
        # motion. What the gate's denominator requires is that the arm does not MOVE
        # during the episode, which is what this reference point isolates.
        if t == SETTLE_STEPS:
            q_ref = q.clone()
        elif q_ref is not None:
            settled_drift.append(float((q - q_ref).abs().max()))
            settled_vel.append(float(robot.data.joint_vel[:, jids].abs().max()))
            # EFFORT SATURATION, the competing explanation for a commanded-frozen arm
            # that keeps moving. The implicit actuator's `effort_limit_sim` is 25 N.m; a
            # joint pinned there cannot hold its pose against gravity and sags steadily
            # rather than settling, which looks identical to drift in a position trace.
            tq = robot.data.applied_torque[:, jids].abs()
            sat_frac.append(float((tq > 0.99 * EFFORT_LIMIT_NM).float().mean()))
            sat_max.append(float(tq.max()))
            moving_mask = (robot.data.joint_vel[:, jids].abs() > 0.01)
            if bool(moving_mask.any()):
                sat_given_moving.append(
                    float((tq[moving_mask] > 0.99 * EFFORT_LIMIT_NM).float().mean()))

    dq = (robot.data.joint_pos[:, jids] - q_meas0).abs()          # (N, 6) final
    per_env = dq.max(dim=1).values                                 # (N,)
    srt = per_env.sort().values
    dqs = (robot.data.joint_pos[:, jids] - q_ref).abs() if q_ref is not None else dq * 0
    srt_s = dqs.max(dim=1).values.sort().values
    return {
        "motion": motion, "left": left,
        "max_abs_cmd_drift_rad": max(cmd_drift),
        "final_abs_cmd_drift_rad": cmd_drift[-1],
        "max_abs_measured_drift_rad": max(meas_drift),
        "final_abs_measured_drift_rad": meas_drift[-1],
        "max_abs_measured_vel_rad_s": float(robot.data.joint_vel[:, jids].abs().max()),
        # DISTRIBUTION, not just the max: one env with an overlapping spawn and a
        # contact impulse is a different finding from every env creeping.
        "final_drift_median_rad": float(srt[len(srt) // 2]),
        "final_drift_p95_rad": float(srt[min(int(0.95 * len(srt)), len(srt) - 1)]),
        "final_drift_max_rad": float(srt[-1]),
        "frac_envs_over_10mrad": float((per_env > 0.01).float().mean()),
        "frac_envs_over_100mrad": float((per_env > 0.10).float().mean()),
        "final_drift_per_joint_max_rad": dq.max(dim=0).values.tolist(),
        # WHEN it happens. A settling transient is over in a few steps; a creep is not.
        # --- the same quantities measured from the SETTLED pose at t = 3 s ---
        "settled_drift_median_rad": float(srt_s[len(srt_s) // 2]),
        "settled_drift_p95_rad": float(srt_s[min(int(0.95 * len(srt_s)), len(srt_s) - 1)]),
        "settled_drift_max_rad": float(srt_s[-1]),
        "settled_drift_max_over_window_rad": max(settled_drift) if settled_drift else float("nan"),
        "settled_frac_envs_over_10mrad": float((dqs.max(dim=1).values > 0.01).float().mean()),
        "settled_max_abs_vel_rad_s": max(settled_vel) if settled_vel else float("nan"),
        # IS THE RESIDUAL MOTION CONTACT? `sample_ground_clear_anchors` screens ground
        # clearance and same-arm self-collision, never clearance against the OTHER arm,
        # so an anchor can place the two arms in contact. Split the settled drift by each
        # env's own closest approach to answer that rather than speculate.
        "settled_drift_median_clear_envs_rad": float(
            dqs.max(dim=1).values[d_min_env > 0.12].median()) if bool((d_min_env > 0.12).any()) else float("nan"),
        "settled_drift_median_close_envs_rad": float(
            dqs.max(dim=1).values[d_min_env <= 0.12].median()) if bool((d_min_env <= 0.12).any()) else float("nan"),
        "frac_envs_closer_than_0p12m": float((d_min_env <= 0.12).float().mean()),
        "settled_frac_joint_steps_at_effort_limit": (
            sum(sat_frac) / len(sat_frac)) if sat_frac else float("nan"),
        "settled_max_applied_torque_nm": max(sat_max) if sat_max else float("nan"),
        "settled_frac_at_effort_limit_given_moving": (
            sum(sat_given_moving) / len(sat_given_moving)) if sat_given_moving else float("nan"),
        "pearson_settled_drift_vs_d_min": float(
            torch.corrcoef(torch.stack([dqs.max(dim=1).values, d_min_env]))[0, 1]),
        "meas_drift_trace_max_rad": meas_drift,
        "min_inter_arm_dist_trace_m": contact,
        "min_inter_arm_dist_m": min(contact),
    }


def _inter_arm_min(env) -> float:
    return float(_inter_arm_per_env(env).min())


def _inter_arm_per_env(env) -> torch.Tensor:
    robot = env.scene["robot"]
    li = [robot.body_names.index(b) for b in
          ("left_link3", "left_link4", "left_link5", "left_link6")]
    ri = [robot.body_names.index(b) for b in
          ("right_link3", "right_link4", "right_link5", "right_link6")]
    lp, rp = robot.data.body_pos_w[:, li], robot.data.body_pos_w[:, ri]
    return (lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values


def check_2_static_right_arm(env) -> dict:
    print("\n" + "=" * 78)
    print("CHECK 2 -- the STATIC right arm is actually static (the gate's denominator)")
    print("=" * 78)
    right = env.action_manager.get_term("right_arm_action")
    steps = args_cli.static_steps

    # THE PASS/FAIL CONDITION. `left="hold"` feeds `a = q_norm()`, which under D1 is
    # exactly "stay where you are", recomputed every step. The right arm's exogenous
    # command is frozen by `set_motion(False)`, so this isolates the one variable Check 2
    # names: does the RIGHT arm's own machinery hold still?
    static_held = _roll(env, right, steps, motion=False, seed=args_cli.seed, left="hold")
    # The MOVING reference holds the left arm too, so it differs from the pass/fail
    # condition in EXACTLY ONE variable: whether the exogenous right arm is moving.
    moving = _roll(env, right, steps, motion=True, seed=args_cli.seed, left="hold")

    # INFORMATIONAL ONLY -- RETIRED AS A CRITERION 2026-08-28 (Stage 3e).
    #
    # `left="zero"` feeds `a = 0`, and under D1 that is the CENTRE OF THE 0.9 ENVELOPE,
    # **not** "hold". So this condition drives the left arm from wherever
    # `reset_joints_by_scale` put it all the way across the envelope at the plant's full
    # 0.15 rad/s, for the ENTIRE measurement window, straight through the workspace the
    # right arm occupies. It is a collision stress-test wearing a static-condition label,
    # and Stage 3d measured it as exactly that: 11x the `left held` drift, correlation
    # with closest approach -0.385 (vs +0.126 held), close-approach rate 15.6% (vs 6.2%),
    # and effort saturation 2.04% (vs 0.52%) -- where Stage 3c established that contact is
    # the ONLY channel reaching the 25 N.m limit.
    #
    # **The real evaluation gate never produces this condition.** Both of its rollouts are
    # driven by the TRAINED searcher from matched random starts under `reseed()`; an
    # untrained arm sweeping to the envelope centre at full speed is a training-time
    # transient that appears in neither the numerator nor the denominator. So this row was
    # never testing anything the gate depends on, and failing on it blocked the run for a
    # condition the run does not contain.
    #
    # Kept and printed because the contact it provokes is real and is the evidence for the
    # anchor-sampler inter-arm screening (a separate, non-blocking improvement). It is
    # labelled INFORMATIONAL everywhere it appears and enters no criterion below.
    static_sweep = _roll(env, right, steps, motion=False, seed=args_cli.seed)

    rows = (("PASS/FAIL  STATIC left a=q_norm (hold)", static_held),
            ("reference  MOVING left a=q_norm (hold)", moving),
            ("[info]     STATIC left a=0 (sweep)", static_sweep))

    print(f"  {steps} steps, {env.num_envs} envs, slew cap {RIGHT_MAX_STEP_RAD:.4f} rad/step")
    print(f"  settle window: t >= {SETTLE_STEPS} steps ({SETTLE_STEPS / 30.0:.1f} s), "
          f"measured over the following {steps - SETTLE_STEPS} steps")
    print(f"\n  {'condition':<40}{'max|dq_cmd|':>13}{'med':>9}{'p95':>9}{'max':>9}{'>10mrad':>9}")
    for name, r in rows:
        print(
            f"  {name:<40}{r['max_abs_cmd_drift_rad']:>13.3e}"
            f"{r['final_drift_median_rad']:>9.4f}{r['final_drift_p95_rad']:>9.4f}"
            f"{r['final_drift_max_rad']:>9.4f}{r['frac_envs_over_10mrad']:>9.3f}"
        )
    print(f"\n  {'condition':<40}{'settled med':>13}{'p95':>9}{'max':>9}{'>10mrad':>9}"
          f"{'d_arm_min':>11}{'effort':>9}")
    for name, r in rows:
        print(
            f"  {name:<40}{r['settled_drift_median_rad']:>13.2e}"
            f"{r['settled_drift_p95_rad']:>9.2e}{r['settled_drift_max_rad']:>9.2e}"
            f"{r['settled_frac_envs_over_10mrad']:>9.3f}"
            f"{r['min_inter_arm_dist_m']:>11.4f}"
            f"{r['settled_frac_joint_steps_at_effort_limit']:>9.4f}"
        )
    print(f"\n  [info] the retired sweep row, for the anchor-screening case: "
          f"clear(d>0.12m) {static_sweep['settled_drift_median_clear_envs_rad']:.2e} vs "
          f"close {static_sweep['settled_drift_median_close_envs_rad']:.2e}, "
          f"pearson {static_sweep['pearson_settled_drift_vs_d_min']:+.3f}")

    # THE CRITERIA, and which measurement each rests on. ALL read `static_held`.
    #
    # The drift measured from the RESET POSE is deliberately NOT a criterion. Reset
    # TELEPORTS the arm to its anchor and an implicit PD actuator then pulls it to
    # whatever pose balances gravity, decaying on `tau = k_d/k_p` (0.583 s worst case).
    # That is a pose OFFSET plus a settling TAIL, not motion -- STAGE 3c isolated it in a
    # bare sim with self-collisions off and it decays to EXACTLY zero. Printed as context.
    #
    # What the gate's denominator requires is that the arm does not MOVE during the
    # episode, so the criteria read the SETTLED window (from t = 3 s = 5.1 tau).
    failures = []
    if static_held["max_abs_cmd_drift_rad"] > 1e-9:
        failures.append(
            f"static q_cmd drifted {static_held['max_abs_cmd_drift_rad']:.3e} rad; "
            "set_motion(False) is not freezing the exogenous command"
        )
    if static_held["settled_drift_median_rad"] > 1e-3:
        failures.append(
            f"static settled drift median {static_held['settled_drift_median_rad']:.3e} "
            f"rad > 1e-3 over the {steps - SETTLE_STEPS}-step window after t = 3 s: the "
            "arm keeps MOVING after it has settled, so the gate's denominator is not a "
            "static condition"
        )
    if static_held["settled_frac_envs_over_10mrad"] > 0.05:
        failures.append(
            f"{static_held['settled_frac_envs_over_10mrad']:.1%} of envs move more than "
            "10 mrad after settling (bar: 5%)"
        )
    if moving["max_abs_cmd_drift_rad"] <= 1e-6:
        failures.append(
            "the MOVING condition did not move either -- the exogenous term is inert and "
            "the gate would be a ratio of two static conditions"
        )
    print(
        f"\n  SCALE: the static arm's settled motion is "
        f"{static_held['settled_drift_median_rad'] / moving['settled_drift_median_rad']:.1%} "
        f"of the moving arm's at the median, "
        f"{static_held['settled_drift_p95_rad'] / moving['settled_drift_p95_rad']:.1%} at p95."
    )

    passed = not failures
    print(f"\nCHECK 2: {'PASS' if passed else 'FAIL'}  (criterion: STATIC left held; "
          f"the sweep row is informational)")
    for f in failures:
        print(f"  ! {f}")
    return {"passed": passed, "failures": failures,
            "criterion": "static_left_held",
            "static_left_held": static_held, "moving": moving,
            "informational_static_left_sweep": static_sweep}


def main() -> None:
    import os

    torch.manual_seed(args_cli.seed)
    outdir = Path(args_cli.outdir or
                  Path(__file__).resolve().parents[2] / "p05_results" / "v5s")
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = DualPiperV5SEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    env = gym.make("Isaac-Dual-Piper-Search-v5S", cfg=cfg).unwrapped

    def _flat(shape) -> int:
        n = 1
        for d in (shape if isinstance(shape, (tuple, list)) else (shape,)):
            n *= int(d)
        return n

    dims = {g: _flat(v) for g, v in env.observation_manager.group_obs_dim.items()}
    print("\nobservation groups:", json.dumps(dims))
    actor = dims["policy"]
    critic = dims["policy"] + dims["critic"]
    print(f"  actor = {actor}-D (want 23)   critic = policy+critic = {critic}-D (want 29)")
    print(f"  action dim = {env.action_manager.total_action_dim} (want 6)")
    dim_ok = (actor == 23 and critic == 29 and env.action_manager.total_action_dim == 6)

    # `left_q_norm` is defined in both v5-R's and v5-S's obs modules and the star imports
    # shadow one with the other. Same body, but asserted rather than assumed.
    from isaac_so_arm101.training.mdp import dual_piper_v5r_obs as _r
    from isaac_so_arm101.training.mdp import dual_piper_v5s_obs as _s
    import inspect
    shadow_ok = (inspect.getsource(_r.left_q_norm).split('"""')[-1].strip()
                 == inspect.getsource(_s.left_q_norm).split('"""')[-1].strip())
    print(f"  left_q_norm shadowing is a no-op: {shadow_ok}")

    env.reset()
    for _ in range(5):
        env.step(torch.zeros(env.num_envs, 6, device=env.device))

    r1 = check_1_sign_consistency(env)
    r2 = check_2_static_right_arm(env)

    result = {
        "obs_dims": dims, "actor_dim": actor, "critic_dim": critic,
        "action_dim": int(env.action_manager.total_action_dim),
        "dims_ok": bool(dim_ok), "left_q_norm_shadow_ok": bool(shadow_ok),
        "check_1_sign_consistency": r1,
        "check_2_static_right_arm": r2,
    }
    (outdir / "v5s_smoke.json").write_text(json.dumps(result, indent=2))

    ok = dim_ok and shadow_ok and r1["passed"] and r2["passed"]
    print("\n" + "=" * 78)
    print(f"SMOKE (geometry + static): {'PASS' if ok else 'FAIL'}")
    print(f"wrote {outdir / 'v5s_smoke.json'}")
    print("=" * 78)

    # HARD EXIT after the results are on disk: `simulation_app.close()` hangs on this env
    # (eval_v5r.py records 45 minutes at 107% CPU inside shutdown). os._exit skips the
    # atexit path, which is the part that hangs.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
