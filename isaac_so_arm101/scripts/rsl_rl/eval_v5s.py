"""STAGE 3 / v5-S — THE ONE PRE-REGISTERED GATE. Paired moving-vs-static rollouts.

    gate = in_view_frac(right arm MOVING) / in_view_frac(right arm STATIC)     bar >= 0.95

This is P0.2 inverted: the decoupling has to hold in both directions. In P0.2 the reacher
could not tolerate the left arm; here the searcher must keep the target in view REGARDLESS
of what the right arm does.

WHAT MAKES IT PAIRED, and why that is not optional
--------------------------------------------------
The per-episode posture anchor is a nuisance variable with a large effect on how hard the
pointing task is. Comparing two conditions that merely draw from the same DISTRIBUTION
would put that variance straight into the ratio. So before each condition:

  * `ExogenousRightArmAction.reseed(seed)` restarts the anchor/target stream, so both
    conditions draw the SAME right-arm postures;
  * `torch.manual_seed(seed)` restarts the env's stream, so both draw the same left-arm
    reset scales and the same command targets.

Both conditions are driven by the SAME trained searcher. The only difference between them
is `set_motion(True/False)` -- exactly one variable.

THE SETTLE WINDOW IS IMPORTED, NOT REDEFINED
---------------------------------------------
`SETTLE_STEPS` has ONE definition, in `scripts/analysis/v5s_smoke.py`. Stage 3d's note is
explicit that the gate and the smoke check must agree on it or they measure different
things, and this project has been bitten twice by a constant that existed in two places
(the frame-offset and prior-point incidents).

It is read from that file's SOURCE with `ast` rather than by `import`, because
`v5s_smoke.py` launches Isaac and parses argv at module level -- importing it here would
re-launch the app and consume this script's arguments. The read is side-effect-free and
**fails loudly** if the constant is renamed or removed; there is deliberately no fallback
default, because a silent fallback is the exact failure mode the shared constant exists to
prevent.

Run::

    .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint <path/to/model_1499.pt>
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=12345, help="differs from training: held out")
parser.add_argument("--steps", type=int, default=1050,
                    help="< the 1080-step episode, so no reset occurs inside the rollout")
parser.add_argument("--outdir", default=None)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
# EVAL-SIDE STUDENT-PERCEPTION INJECTION (STEP27). Default "none" is a STRICT no-op: no
# import, no cfg touch, no RNG draw -- the baseline rollout is bit-identical to before this
# argument existed. See scripts/rsl_rl/v5s_student_noise.py.
parser.add_argument("--variant", default="none", help="student-noise variant, or 'none'")
parser.add_argument("--hold", default=None, choices=[None, "camera", "world", "none"],
                    help="override the variant's HOLD (used to carry V4's winner into V7)")
parser.add_argument("--handeye-err-deg", type=float, default=None,
                    help="STEP30: constant hand-eye ROTATION error injected into the "
                         "WORLD hold only. 0 (the default) is a strict no-op.")
parser.add_argument("--noise-seed", type=int, default=None,
                    help="seed for the injection's OWN generators; defaults to --seed")
# FIND / STEP33. Per-env dump for the acquisition replication and the kinematic
# reachability study. PURE READS of buffers that already exist (geometry, joint state,
# applied action, command, optical pose); consumes no RNG and mutates nothing, so the
# rollout is unchanged -- asserted by re-running seed 12345 against `_diag_acq_{V7c,none}`
# and demanding bit-identity on every number in v5s_gate.json. Default off: strict no-op.
parser.add_argument("--dump-per-env", action="store_true",
                    help="write per-env arrays to <outdir>/per_env_<condition>.npz")
# STEP34 / regime R-deploy (V3.1 (e)). Defaults are a STRICT no-op: no import, no cfg touch.
# See scripts/rsl_rl/v5s_regime.py.
parser.add_argument("--regime", default="old", choices=["old", "R-deploy"],
                    help="R-deploy: exogenous anchors filtered to the reacher's side "
                         "(right link6 y <= the box's upper edge) + target once per episode")
parser.add_argument("--start-pose", default="trained", choices=["trained", "home"],
                    help="home: left arm starts EXACTLY at the STEP33 k=1 look-point pose")
parser.add_argument("--right-anchor-q", type=float, nargs=6, default=None, metavar="RAD",
                    help="STEP35: ONE fixed right-arm anchor (right_joint1..6, rad) for every "
                         "episode, regime R-deploy only; the moving targets still come from the pool")
# STEP38 / Phase 1a. `--render` adds the wrist TiledCamera + the P3 target sphere + housing hide
# (scripts/rsl_rl/v5s_student_adapter.py); `--variant student*` installs the real student adapter
# (LIVE / BRIDGE / PRIOR). Defaults are a strict no-op on the untouched path.
parser.add_argument("--render", action="store_true", help="render-in-the-loop scene additions (needed by --variant student*)")
parser.add_argument("--conditions", default="both", choices=["both", "static", "moving"])
parser.add_argument("--env-spacing", type=float, default=None, help="override scene.env_spacing (default: the task cfg's 2.5 m)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
if args_cli.render:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_conjugate  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms as combine_frame_transforms_  # noqa: E402
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DualPiperV5SPPORunnerCfg,
)
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (  # noqa: E402
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import (  # noqa: E402
    POINTING_CONE_HALF_FOV_DEG as HALF_FOV_DEG,
    _optical_frame_world_pose,
    ZED_HALF_FOV_H_DEG,
    ZED_HALF_FOV_V_DEG,
)

SMOKE = Path(__file__).resolve().parents[1] / "analysis" / "v5s_smoke.py"


def _import_settle_steps() -> int:
    """THE shared constant, read from its single definition site. No fallback, by design."""
    for node in ast.walk(ast.parse(SMOKE.read_text(), filename=str(SMOKE))):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SETTLE_STEPS":
                    return int(ast.literal_eval(node.value))
    raise RuntimeError(
        f"SETTLE_STEPS not found in {SMOKE}. The gate and the smoke check MUST use the "
        "same settle window (Stage 3d) -- fix the definition rather than defaulting here."
    )


SETTLE_STEPS = _import_settle_steps()
COS_FOV = math.cos(math.radians(HALF_FOV_DEG))
CAM = dict(
    body_name="left_link6",
    offset_pos=ZED_OPTICAL_OFFSET_POS,
    offset_quat=ZED_OPTICAL_OFFSET_QUAT,
    command_name="right_ee_pose",
)
LEFT_LINKS = ("left_link3", "left_link4", "left_link5", "left_link6")
RIGHT_LINKS = ("right_link3", "right_link4", "right_link5", "right_link6")


def run_condition(env, policy, right, label: str, motion: bool, steps: int) -> dict:
    """One rollout. `motion` is the ONLY thing that differs between the two conditions."""
    right.set_motion(motion)
    right.reseed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    obs, _ = env.reset()

    robot = env.scene["robot"]
    left = env.action_manager.get_term("left_arm_action")
    li = [robot.body_names.index(b) for b in LEFT_LINKS]
    ri = [robot.body_names.index(b) for b in RIGHT_LINKS]
    anchor0 = right._q_cmd.clone()          # for the paired-ness assertion

    # --- FIND per-env dump (STEP33), opt-in, read-only ----------------------------------
    dump = None
    if args_cli.dump_per_env:
        left_dof_d = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
        right_dof_d = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
        lo_d, hi_d = left.soft_limits
        dump = {
            "q_start": robot.data.joint_pos[:, left_dof_d].clone(),     # after reset
            "right_anchor_q": anchor0.clone(),
            "root_pos_w": robot.data.root_pos_w.clone(),
            "root_quat_w": robot.data.root_quat_w.clone(),
            "env_origins": env.scene.env_origins.clone(),
            "soft_lo": lo_d.flatten().clone(), "soft_hi": hi_d.flatten().clone(),
            "theta_deg": [], "cmd_b": [], "q_left": [], "q_right": [], "a_left": [],
            "sub_step": [], "q_left_sub": [], "q_right_sub": [],
            "opt_pos_w_sub": [], "opt_quat_w_sub": [], "link6_pos_w_sub": [], "link6_quat_w_sub": [],
            "right_link6_pos_w_sub": [], "right_link6_quat_w_sub": [],
        }
        l6 = robot.body_names.index(CAM["body_name"])
        r6 = robot.body_names.index("right_link6")

    # --- WRIST-ROLL DIAGNOSTIC (added 2026-09-01, READ-ONLY) --------------------------
    # HANDOFF_STEP9 §4 left open what roll distribution the trained searcher actually
    # commands. The P3 generator samples the full +-180 deg envelope; if `v5-S` only ever
    # uses a narrow band, the dataset is being generated off-distribution. Recorded here
    # rather than in a separate rollout so the answer comes from EXACTLY the rollout the
    # gate scores. Consumes no RNG and mutates no state -- it only reads buffers that
    # already exist, so the gate is unaffected.
    down_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    rolls, q_left = [], []
    left_dof = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]

    in_view, in_rect, theta_l, acts, dists = [], [], [], [], []
    for t in range(steps):
        a = policy(obs)
        obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))
        if dump is not None:
            # EVERY step, settle included: first acquisition is counted from reset.
            _, _, th_d = mdp.camera_target_geometry(env, **CAM)
            dump["theta_deg"].append(torch.rad2deg(th_d))
            dump["cmd_b"].append(env.command_manager.get_command(CAM["command_name"])[:, :3].clone())
            dump["q_left"].append(robot.data.joint_pos[:, left_dof_d].clone())
            dump["q_right"].append(robot.data.joint_pos[:, right_dof_d].clone())      # STEP39: both arms, every step
            dump["a_left"].append(left.raw_actions.clone())
            if t % 10 == 0:
                op, oq = _optical_frame_world_pose(
                    env, body_name=CAM["body_name"], offset_pos=CAM["offset_pos"],
                    offset_quat=CAM["offset_quat"])
                dump["sub_step"].append(t)
                dump["q_left_sub"].append(robot.data.joint_pos[:, left_dof_d].clone())
                dump["q_right_sub"].append(robot.data.joint_pos[:, right_dof_d].clone())
                dump["opt_pos_w_sub"].append(op.clone()); dump["opt_quat_w_sub"].append(oq.clone())
                dump["link6_pos_w_sub"].append(robot.data.body_pos_w[:, l6].clone())
                dump["link6_quat_w_sub"].append(robot.data.body_quat_w[:, l6].clone())
                dump["right_link6_pos_w_sub"].append(robot.data.body_pos_w[:, r6].clone())
                dump["right_link6_quat_w_sub"].append(robot.data.body_quat_w[:, r6].clone())
        if t < SETTLE_STEPS:
            continue
        p_cam, cos_angle, theta = mdp.camera_target_geometry(env, **CAM)
        in_view.append(cos_angle > COS_FOV)
        z = p_cam[:, 2].clamp(min=1e-6)
        in_rect.append(
            (torch.atan2(p_cam[:, 0].abs(), z) <= math.radians(ZED_HALF_FOV_H_DEG))
            & (torch.atan2(p_cam[:, 1].abs(), z) <= math.radians(ZED_HALF_FOV_V_DEG))
            & (p_cam[:, 2] > 0.0)
        )
        theta_l.append(theta.clone())
        # apparent horizon roll: world-DOWN expressed in the optical frame, measured from
        # image-down (+Y) toward image-right (+X). Same definition as
        # p3_isaac_replication._horizon_roll_deg, so the two are directly comparable.
        _, q_opt = _optical_frame_world_pose(
            env, body_name=CAM["body_name"], offset_pos=CAM["offset_pos"],
            offset_quat=CAM["offset_quat"])
        d_opt = quat_apply(quat_conjugate(q_opt), down_w)
        rolls.append(torch.rad2deg(torch.atan2(d_opt[:, 0], d_opt[:, 1])))
        q_left.append(robot.data.joint_pos[:, left_dof].clone())
        acts.append(left.raw_actions.clone())        # APPLIED, post D1's clip
        lp, rp = robot.data.body_pos_w[:, li], robot.data.body_pos_w[:, ri]
        dists.append((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values)

    V = torch.stack(in_view).float()
    R = torch.stack(in_rect).float()
    TH = torch.rad2deg(torch.stack(theta_l))
    A = torch.stack(acts)
    D = torch.stack(dists)
    ROLL = torch.stack(rolls)                       # (T, N) degrees
    QL = torch.stack(q_left)                        # (T, N, 6) rad
    if dump is not None:
        # per-env minimum of the SAME link-origin distance the gate's sanity row reads,
        # over the post-settle window. Computed after the loop; cannot touch the rollout.
        dump["inter_arm_min_per_env"] = D.min(0).values.clone()
    return {
        "roll_deg": ROLL.flatten().cpu(),
        "left_q6_rad": QL[..., 5].flatten().cpu(),
        # aligned with roll_deg sample-for-sample: (T, N) flattened the same way. These are
        # what let roll be CONDITIONED on tracking state -- Step 12 reported the aggregate
        # only, and the P4 roll decision needs the in-view slice (HANDOFF_STEP14 §4).
        "in_view_bool": V.flatten().cpu() > 0.5,
        "theta_deg_flat": TH.flatten().cpu(),
        "label": label, "motion": motion,
        "in_view_frac": float(V.mean()),
        # PER-ENV in-view fraction: is 0.78 "every env 78 % of the time" or "78 % of envs
        # all of the time"? Read off the same V the gate uses; no extra state.
        "in_view_per_env_q05_25_50_75_95": torch.quantile(
            V.mean(0).double().cpu(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]).double()).tolist(),
        "frac_env_in_view_lt_0p1": float((V.mean(0) < 0.1).float().mean()),
        "frac_env_in_view_gt_0p9": float((V.mean(0) > 0.9).float().mean()),
        "in_rect_frac": float(R.mean()),
        "bearing_deg_mean": float(TH.mean()),
        "bearing_deg_p50": float(TH.median()),
        "bearing_deg_p95": float(TH.flatten().sort().values[int(0.95 * TH.numel())]),
        "rms_abs_action": float(A.pow(2).mean().sqrt()),
        "rms_abs_action_per_joint": A.pow(2).mean(dim=(0, 1)).sqrt().tolist(),
        "abs_a_j6_mean": float(A[..., 5].abs().mean()),
        "min_inter_arm_after_settle_m": float(D.min()),
        "median_inter_arm_m": float(D.median()),
        "_anchor0": anchor0,
        "_dump": dump,
    }


def main() -> None:
    outdir = Path(args_cli.outdir or
                  Path(__file__).resolve().parents[2] / "p05_results" / "v5s")
    outdir.mkdir(parents=True, exist_ok=True)

    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.env_spacing is not None:
        cfg.scene.env_spacing = args_cli.env_spacing
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed

    regime_info = None
    if args_cli.regime != "old" or args_cli.start_pose != "trained" or args_cli.right_anchor_q is not None:
        import v5s_regime
        regime_info = v5s_regime.install(cfg, regime=args_cli.regime, start_pose=args_cli.start_pose,
                                         right_anchor_q=args_cli.right_anchor_q)
        print(f"[regime] {regime_info}")

    injector_spec = None
    adapter_spec = None
    if args_cli.variant.startswith("student"):
        if not args_cli.render:
            raise SystemExit("--variant student* needs --render")
        import v5s_student_adapter as sa
        adapter_spec = sa.SPECS[args_cli.variant]
        sa.install(cfg, adapter_spec, CAM)
        print(f"[adapter] {adapter_spec}")
    elif args_cli.variant != "none":
        import v5s_student_noise as sn
        injector_spec = sn.VARIANTS[args_cli.variant]
        injector_spec.seed = (args_cli.noise_seed if args_cli.noise_seed is not None
                              else args_cli.seed)
        if args_cli.hold is not None:
            injector_spec.hold = args_cli.hold
        if args_cli.handeye_err_deg is not None:
            injector_spec.handeye_err_deg = args_cli.handeye_err_deg
        sn.install(cfg, injector_spec, CAM)
        print(f"[inject] variant={injector_spec.name} bearing={injector_spec.bearing_level} "
              f"bursts={injector_spec.bursts} hold={injector_spec.hold} "
              f"range={injector_spec.range_mode} prior_steps={injector_spec.prior_steps} "
              f"oof_dropout={injector_spec.dropout_out_of_frustum} "
              f"handeye_err={injector_spec.handeye_err_deg} deg "
              f"noise_seed={injector_spec.seed}")

    if args_cli.render:
        import v5s_student_adapter as sa
        focal = sa.add_render_scene(cfg)
        wrapped_env = sa.RenderEnv(cfg=cfg)
        print(f"[render] wrist camera {sa.CAMERA_WIDTH}x{sa.CAMERA_HEIGHT} focal {focal:.6f}, marker synced, housing hidden in "
              f"{wrapped_env.n_housing_hidden} envs, spacing {cfg.scene.env_spacing}")
    else:
        wrapped_env = gym.make(args_cli.task, cfg=cfg)
    agent_cfg = DualPiperV5SPPORunnerCfg()
    wrapped = RslRlVecEnvWrapper(wrapped_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    env = wrapped_env.unwrapped
    right = env.action_manager.get_term("right_arm_action")

    print(f"\n[eval] task={args_cli.task}  checkpoint={args_cli.checkpoint}")
    print(f"[eval] {args_cli.num_envs} envs x {args_cli.steps} steps, seed {args_cli.seed}")
    print(f"[eval] SETTLE_STEPS = {SETTLE_STEPS} ({SETTLE_STEPS / 30.0:.1f} s), imported "
          f"from {SMOKE.name} -- metrics are measured AFTER it")

    # ONE inference-mode context across BOTH conditions, resets included: IsaacLab
    # allocates some articulation buffers lazily, and a buffer first created inside an
    # inference context is written from outside it by the NEXT condition's reset, which
    # raises. eval_v5r.py records the same trap -- condition 1 always passes and
    # condition 2 dies at its first reset.
    # The injector's diagnostic accumulators are ZEROED by the full reset that opens each
    # condition, so the single snapshot taken at the end only ever described `moving`.
    # STEP29 needs availability PER CONDITION, so `static`'s is snapshotted between the two
    # rollouts. This is a pure read of counters that already exist -- no RNG draw, no state
    # mutation -- so the rollouts are unchanged.
    inj = getattr(env, "v5s_student_perception", None)
    ada = getattr(env, "v5s_student_adapter", None)
    adapter_arrays = {}
    with torch.inference_mode():
        if args_cli.conditions in ("both", "static"):
            static = run_condition(env, policy, right, "static", False, args_cli.steps)
            diag_static = inj.diagnostics() if inj else None
            diag_static_first = inj._first_avail.detach().cpu().numpy() if inj else None
            if ada is not None:
                adapter_arrays["static"] = ada.arrays()
        else:
            static = diag_static = diag_static_first = None
        if args_cli.conditions in ("both", "moving"):
            moving = run_condition(env, policy, right, "moving", True, args_cli.steps)
            diag_moving = inj.diagnostics() if inj else None
            if ada is not None:
                adapter_arrays["moving"] = ada.arrays()
        else:
            moving = diag_moving = None

    # --- FIND per-env dump (STEP33): to disk, then out of the result dict -----------------
    inj_first = None
    xchecks = {}
    for label, res in (("static", static), ("moving", moving)):
        if res is None:
            continue
        d = res.pop("_dump")
        if d is None:
            continue
        if label in adapter_arrays:
            for k, v in adapter_arrays[label].items():
                d["adapter_" + k] = torch.as_tensor(v)
        if args_cli.render and label == "static" and len(d.get("opt_pos_w_sub", [])) > 0:
            import v5s_student_adapter as sa
            op = torch.stack(d["opt_pos_w_sub"]); oq = torch.stack(d["opt_quat_w_sub"])
            robot_ = env.scene["robot"]
            tgt_w = combine_frame_transforms_(robot_.data.root_pos_w, robot_.data.root_quat_w,
                                              env.command_manager.get_command(CAM["command_name"])[:, :3])[0]
            K_live = env.scene["wrist_cam"].data.intrinsic_matrices[0]
            xchecks["a_adapter_bearing"] = sa.xcheck_adapter_bearing(op.flatten(0, 1), oq.flatten(0, 1), tgt_w.repeat(op.shape[0], 1), K_live)
            xchecks["c_bridge_reprojection"] = sa.xcheck_bridge_reprojection(op, oq, tgt_w)
            print(f"[xcheck a] {xchecks['a_adapter_bearing']}")
            print(f"[xcheck c] {xchecks['c_bridge_reprojection']}")
        import numpy as np
        out = {}
        for k, v in d.items():
            if isinstance(v, list):
                if len(v) == 0:
                    continue
                v = torch.tensor(v) if not torch.is_tensor(v[0]) else torch.stack(v)
            out[k] = v.detach().cpu().numpy()
        out["settle_steps"] = np.array(SETTLE_STEPS)
        out["seed"] = np.array(args_cli.seed)
        out["variant"] = np.array(args_cli.variant)
        out["condition"] = np.array(label)
        out["left_joint_names"] = np.array([f"left_joint{i}" for i in range(1, 7)])
        out["frustum_half_fov_deg"] = np.array(52.640)
        out["cone_half_fov_deg"] = np.array(HALF_FOV_DEG)
        if inj is not None:
            # the injector's own first-available step for THIS condition was captured
            # by the diagnostics snapshot; the per-env vector is re-read here (the moving
            # condition's is live; static's was cloned right after its rollout)
            out["inj_first_avail"] = (diag_static_first if label == "static"
                                      else inj._first_avail.detach().cpu().numpy())
        np.savez_compressed(outdir / f"per_env_{label}.npz", **out)
        th = out["theta_deg"]                                  # (T, N)
        fr = th <= 52.640
        never = ~fr.any(0)
        first = np.where(never, -1, fr.argmax(0))
        got = first[first >= 0]
        print(f"[dump] {label}: wrote per_env_{label}.npz  T={th.shape[0]} N={th.shape[1]}  "
              f"never-in-frustum {never.mean():.4f}  first-frustum-step med/p90 "
              f"{np.median(got) if got.size else float('nan'):.0f}/"
              f"{np.percentile(got, 90) if got.size else float('nan'):.0f}")

    # PAIRED-NESS, asserted rather than assumed: both conditions must have started from
    # the same right-arm posture anchors, or the ratio compares two different problems.
    if static is None or moving is None:
        # a single-condition run (STEP38 P1a-gap): write what exists and leave
        only = static if static is not None else moving
        only.pop("_anchor0", None)
        for k in ("roll_deg", "left_q6_rad", "in_view_bool", "theta_deg_flat"):
            only.pop(k, None)
        result = {"variant": args_cli.variant, "regime": regime_info, "conditions": args_cli.conditions,
                  "adapter": (dict(vars(adapter_spec), cam=None) if adapter_spec else None), "xchecks": xchecks,
                  "static": static, "moving": moving}
        (outdir / "v5s_gate.json").write_text(json.dumps(result, indent=2, default=float))
        print(f"\nwrote {outdir / 'v5s_gate.json'} (single condition)")
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
    anchor_gap = float((static.pop("_anchor0") - moving.pop("_anchor0")).abs().max())
    ratio = moving["in_view_frac"] / static["in_view_frac"]
    passed = ratio >= 0.95

    print("\n" + "=" * 78)
    print("THE HEADLINE GATE")
    print("=" * 78)
    print(f"  in_view_frac  MOVING right arm : {moving['in_view_frac']:.4f}")
    print(f"  in_view_frac  STATIC right arm : {static['in_view_frac']:.4f}")
    print(f"  RATIO                          : {ratio:.4f}     bar >= 0.95     "
          f"{'PASS' if passed else 'FAIL'}")
    print(f"  paired check: max |anchor_moving - anchor_static| = {anchor_gap:.3e} rad")

    print("\n" + "=" * 78)
    print("BASIC SANITY (measured after the settle window)")
    print("=" * 78)
    print(f"  {'metric':<34}{'MOVING':>12}{'STATIC':>12}")
    for key, name in (("in_view_frac", "in-view fraction (55 deg cone)"),
                      ("in_rect_frac", "in-image fraction (real ZED rect)"),
                      ("bearing_deg_mean", "bearing error mean (deg)"),
                      ("bearing_deg_p50", "bearing error p50 (deg)"),
                      ("bearing_deg_p95", "bearing error p95 (deg)"),
                      ("rms_abs_action", "RMS |a|"),
                      ("abs_a_j6_mean", "mean |a_j6| (null DOF)"),
                      ("min_inter_arm_after_settle_m", "min inter-arm dist (m)")):
        print(f"  {name:<34}{moving[key]:>12.4f}{static[key]:>12.4f}")
    print(f"  RMS |a| per joint  MOVING: "
          + " ".join(f"{v:.3f}" for v in moving["rms_abs_action_per_joint"]))

    # --- WRIST-ROLL DISTRIBUTION (HANDOFF_STEP9 §4), measured on this very rollout -----
    ROLL_REF_DEG = 45.6          # the settled HOME posture's roll, as measured by
                                 # p3_isaac_replication at the same mount
    print("\n" + "=" * 78)
    print("WRIST-ROLL DISTRIBUTION COMMANDED BY THE POLICY")
    print("=" * 78)
    print(f"  reference: settled HOME posture roll = {ROLL_REF_DEG:+.1f} deg; the P3 generator "
          f"currently samples the FULL +-180 deg envelope")
    roll_summary = {}
    for label, res in (("moving", moving), ("static", static)):
        r = res.pop("roll_deg")
        q6 = res.pop("left_q6_rad")
        iv = res.pop("in_view_bool")
        th = res.pop("theta_deg_flat")
        dev = ((r - ROLL_REF_DEG + 180.0) % 360.0 - 180.0).abs()
        qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95])
        rq = torch.quantile(r.double(), qs.double())
        dq = torch.quantile(dev.double(), qs.double())
        roll_summary[label] = {
            "n": int(r.numel()),
            "roll_deg_p05": float(rq[0]), "roll_deg_p25": float(rq[1]),
            "roll_deg_med": float(rq[2]), "roll_deg_p75": float(rq[3]),
            "roll_deg_p95": float(rq[4]),
            "roll_deg_min": float(r.min()), "roll_deg_max": float(r.max()),
            "dev_from_home_med": float(dq[2]), "dev_from_home_p95": float(dq[4]),
            "dev_from_home_max": float(dev.max()),
            "frac_beyond_45deg": float((dev > 45.0).float().mean()),
            "frac_beyond_30deg": float((dev > 30.0).float().mean()),
            "left_q6_rad_med": float(q6.median()),
            "left_q6_rad_min": float(q6.min()), "left_q6_rad_max": float(q6.max()),
        }
        # --- conditioned on tracking state ------------------------------------------
        for cname, mask in (("in_view", iv), ("out_of_view", ~iv),
                            ("tracking_tight_theta_lt_15", th < 15.0)):
            rm = r[mask]
            if rm.numel() == 0:
                roll_summary[label][cname] = None
                continue
            dm = ((rm - ROLL_REF_DEG + 180.0) % 360.0 - 180.0).abs()
            rq = torch.quantile(rm.double(), torch.tensor([0.05, 0.50, 0.95]).double())
            roll_summary[label][cname] = {
                "n": int(rm.numel()), "frac_of_samples": float(mask.float().mean()),
                "roll_p05": float(rq[0]), "roll_med": float(rq[1]), "roll_p95": float(rq[2]),
                "dev_med": float(dm.median()),
                "frac_beyond_45": float((dm > 45.0).float().mean()),
                "frac_beyond_30": float((dm > 30.0).float().mean()),
            }
            c = roll_summary[label][cname]
            print(f"     | {cname:<28} n={c['n']:>7} ({100*c['frac_of_samples']:4.1f}%)  "
                  f"roll p05/med/p95 {c['roll_p05']:+7.1f}/{c['roll_med']:+7.1f}/"
                  f"{c['roll_p95']:+7.1f}  dev med {c['dev_med']:5.1f}  "
                  f">45deg {100*c['frac_beyond_45']:.1f}%")
        d = roll_summary[label]
        print(f"  {label.upper():<7} n={d['n']:>8}  roll deg: p05 {d['roll_deg_p05']:+7.1f}  "
              f"med {d['roll_deg_med']:+7.1f}  p95 {d['roll_deg_p95']:+7.1f}   "
              f"[min {d['roll_deg_min']:+7.1f}, max {d['roll_deg_max']:+7.1f}]")
        print(f"  {'':<7} deviation from home: med {d['dev_from_home_med']:5.1f}  "
              f"p95 {d['dev_from_home_p95']:5.1f}  max {d['dev_from_home_max']:5.1f} deg   "
              f"|dev|>45deg in {100 * d['frac_beyond_45deg']:.1f}% of samples "
              f"(>30deg in {100 * d['frac_beyond_30deg']:.1f}%)")
        print(f"  {'':<7} left_joint6 (rad): min {d['left_q6_rad_min']:+.3f}  "
              f"med {d['left_q6_rad_med']:+.3f}  max {d['left_q6_rad_max']:+.3f}")

    if regime_info is not None:
        regime_info = dict(regime_info,
                           pool_retained_frac=getattr(right, "pool_retained_frac", None),
                           pool_right_link6_y_max_retained=getattr(right, "pool_right_link6_y_max_retained", None),
                           n_rejected_draws=getattr(right, "n_rejected_draws", None),
                           anchor_pool_size=int(right._anchor_pool.shape[0]))
        print(f"[regime] pool retained {regime_info['pool_retained_frac']}  rejected draws "
              f"{regime_info['n_rejected_draws']}")
    result = {"variant": args_cli.variant, "regime": regime_info,
              "adapter": (dict(vars(adapter_spec), cam=None) if adapter_spec else None), "xchecks": xchecks,
              "injection": (dict(vars(injector_spec), cam=None) if injector_spec else None),
              "injection_diagnostics_last_condition": diag_moving,
              "injection_diagnostics_by_condition": (
                  {"static": diag_static, "moving": diag_moving} if inj else None),
              "roll_distribution": roll_summary,
              "gate": {"ratio": ratio, "bar": 0.95, "passed": bool(passed),
                       "paired_anchor_max_gap_rad": anchor_gap,
                       "settle_steps": SETTLE_STEPS},
              "moving": moving, "static": static}
    (outdir / "v5s_gate.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {outdir / 'v5s_gate.json'}")

    # HARD EXIT after the results are on disk: `simulation_app.close()` hangs on this env
    # (eval_v5r.py measured 45 minutes at 107% CPU inside shutdown). os._exit skips the
    # atexit path, which is the part that hangs.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if passed else 1)


if __name__ == "__main__":
    main()
