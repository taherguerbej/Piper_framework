# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""P0.2 — frozen-v3 compatibility harness (TEACHER_STUDENT_STRATEGY_V2.md §7.2).

THE QUESTION
------------
How much left-arm freedom does the frozen v3 teacher tolerate before its RIGHT-arm
reaching degrades?

v3 emits a 12-D action covering both arms. The proposed architecture (STRATEGY §6)
gives the left arm to a separate search policy and keeps only v3's right-arm output.
That is only viable if v3's right-arm behaviour depends on the left arm through the
target estimate and the collision channel — and NOT through a learned coupling to its
own left-arm output. This script measures that, by overriding the left half of the
action after the policy call and before ``env.step``, under four conditions:

    A  v3's own left action, untouched            (control)
    B  v3's left action + bounded perturbation    (graded departure; tolerance knee)
    C  scripted, clamp-legal camera sweep         (realistic search; also P5 baseline B)
    D  smooth OU random search                    (upper bound on an untrained searcher)

WHAT IS AND IS NOT MODIFIED
---------------------------
Nothing about the frozen checkpoint, the observation contract, the action scales or the
registered task defaults is touched. The left-action override and the estimator's noise
parameters are applied to the live instances after env creation, the same way
``eval_noise_envelope.py`` does it. The left-arm authority contract (P0.1) is enforced
every step by ``contract.check_left_provenance``.

TWO CORRECTIONS TO THE EXISTING SWEEP, both required by §7.2
------------------------------------------------------------
1. ``--discard_s`` defaults to 0.0 here, not 2.0. The acquisition window is the phase
   this experiment is about. NOTE this changes only the staleness/acquisition
   statistics: the error metrics are computed over the trailing ``--final_window_s`` of
   each episode either way, so condition A's error columns stay directly comparable to
   ``noise_envelope_results.csv``.
2. ``--burst_visible_steps`` / ``--burst_occluded_steps`` enable correlated dropout, so
   the sustained-staleness regime can be tested at all. The existing i.i.d.
   ``extra_dropout_prob`` cannot produce runs longer than a step or two.

READING THE OUTPUT
------------------
- Headline is ``success_at_3cm``. Never cite a ``verdict``-style pass on 5 cm: every
  cell of the existing 24-cell sweep passes that bar, including the 0.148 one.
- ``obs_l2_*`` columns are the per-term-group divergence of the 51-D vector v3 receives
  from the vector it received under condition A at the same step of the same seed.
  They localise WHICH input group goes out of distribution — "the estimate got worse"
  and "the left-arm proprioception went OOD" are different findings.
  CAVEAT, stated because it bounds the interpretation: runs are seed-paired, not
  trajectory-paired. Once the left arm is driven differently the states genuinely
  diverge, so these numbers measure divergence from the control run, not a
  counterfactual on an identical trajectory.

Example::

    python -u scripts/rsl_rl/eval_frozen_teacher_compat.py \
        --task Isaac-Dual-Piper-Teacher-Reach-Play-v0 --num_envs 128 --episodes 3
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="P0.2 frozen-v3 left-arm compatibility sweep.")
parser.add_argument("--num_envs", type=int, default=128, help="Number of parallel envs per condition.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=0, help="Env seed, re-applied before every condition (pairing).")
parser.add_argument("--source_seed", type=int, default=0, help="Seed for the left-arm sources' own RNG.")
parser.add_argument("--episodes", type=int, default=3, help="Full episodes per condition.")
parser.add_argument(
    "--discard_s",
    type=float,
    default=0.0,
    help="Acquisition seconds discarded from the staleness stats. DEFAULT 0 (see module docstring).",
)
parser.add_argument(
    "--final_window_s", type=float, default=1.0, help="Trailing window per episode used for the error metrics."
)
parser.add_argument(
    "--conditions", type=str, nargs="+", default=["A", "B", "C", "D"], help="Subset of A B C D E R to run. E and R are built from condition A and require it."
)
parser.add_argument(
    "--perturb_list", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4], help="Condition B: |delta|_inf grid."
)
parser.add_argument(
    "--sweep_amp_list", type=float, nargs="+", default=[0.15, 0.3, 0.5], help="Condition C: sweep amplitudes (rad)."
)
parser.add_argument(
    "--sweep_period_s",
    type=float,
    default=None,
    help="Condition C: sweep period (s). Default: the shortest rate-feasible period per amplitude.",
)
parser.add_argument(
    "--sweep_joints", type=int, nargs="+", default=[0], help="Condition C: left joint indices to sweep (0-based)."
)
parser.add_argument("--ou_sigma_list", type=float, nargs="+", default=[0.2, 0.4], help="Condition D: OU sigma (rad).")
parser.add_argument("--ou_tau_s", type=float, default=2.0, help="Condition D: OU correlation time (s).")
parser.add_argument("--noise_std", type=float, default=0.01, help="Estimator noise_std (m). Training value: 0.01.")
parser.add_argument("--bias_mag", type=float, default=0.01, help="Estimator bias_mag (m). Training value: 0.01.")
parser.add_argument("--extra_dropout_prob", type=float, default=0.0, help="i.i.d. per-step detection dropout.")
parser.add_argument(
    "--burst_visible_steps", type=float, default=None, help="Correlated dropout: mean VISIBLE dwell (policy steps)."
)
parser.add_argument(
    "--burst_occluded_steps", type=float, default=None, help="Correlated dropout: mean OCCLUDED dwell (policy steps)."
)
parser.add_argument(
    "--spoof_obs_groups",
    type=str,
    nargs="+",
    default=[],
    help=(
        "MECHANISM DIAGNOSTIC. Overwrite these observation term groups with condition A's "
        "step-aligned values while the physics keeps following this condition's own trajectory. "
        "Decomposes the A-vs-C gap into observation-mediated and physical components: if spoofing "
        "every left-arm group restores A's performance, the degradation is entirely observational. "
        "Accepts term GROUPS (left_proprio left_last_action camera_pose inter_arm) or single "
        "TERMS (left_joint_pos_rel left_joint_vel_rel ...). NOTE that spoofing position or "
        "velocity ALONE hands the policy a kinematically inconsistent pair the network never "
        "saw in training, which is a confound on top of the one being measured. NOT a deployable "
        "architecture -- it hands v3 an observation that contradicts reality, like --shadow_*."
    ),
)
parser.add_argument(
    "--log_right_track",
    action="store_true",
    help=(
        "READ-ONLY: right-arm position-tracking statistics (commanded q_des vs measured q, and "
        "joint speed). NOTE there is no OSCBF filter in this loop -- Isaac Lab applies joint "
        "position targets straight to the articulation, so 'filter intervention' has no referent "
        "here. Deflection is the sim analogue and captures real physical interference."
    ),
)
parser.add_argument(
    "--log_left_state",
    action="store_true",
    help=(
        "READ-ONLY instrumentation: accumulate per-joint left-arm position statistics against the "
        "hard limits and the 0.9 soft envelope, and write them to <out>.leftstate.csv. Observes "
        "only — it feeds no observation, action or reward, and changes nothing about the run."
    ),
)
parser.add_argument(
    "--shadow_left_last_action",
    type=str,
    default="none",
    choices=["none", "native", "native_shuffled"],
    help=(
        "MECHANISM DIAGNOSTIC (default none = the normal contract). Decouples what physically "
        "drives the left arm from what the teacher is TOLD drove it, to test whether the P0.2 "
        "collapse is caused by the left_last_action distribution mismatch or by the physical "
        "left-arm state going OOD. 'native': dims 12-17 carry v3's own left action from the same "
        "policy evaluation step. 'native_shuffled': the same native actions permuted across envs "
        "— an exact match to the native marginal distribution that is causally unrelated to this "
        "env's arm. NEITHER IS A DEPLOYABLE ARCHITECTURE: both deliberately make the observation "
        "inconsistent with reality, and they violate the P0.1 contract by construction. Applied "
        "to non-control conditions only, so condition A stays the native reference."
    ),
)
parser.add_argument(
    "--oracle_estimate",
    action="store_true",
    help=(
        "Bypass the FOV cone so the target estimate never goes stale. This is the CONTROL that "
        "separates the two reasons a condition can fail: a degraded estimate (the legitimate "
        "channel — the camera is not pointing at the target) versus a learned coupling from v3's "
        "right arm to its own left-arm output (the thing P0.2 is actually asking about). Run each "
        "condition BOTH ways; only the oracle run can reject Architecture B."
    ),
)
parser.add_argument(
    "--rate_limit_rad", type=float, default=None, help="Rate limit for conditions C/D (rad/step). Default: 0.005."
)
parser.add_argument("--out", type=str, default="frozen_teacher_compat_results.csv", help="Output CSV path.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# headless numerical sweep, never rendered
args_cli.headless = True
args_cli.enable_cameras = False

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import os

import gymnasium as gym
import numpy as np
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import combine_frame_transforms

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import isaac_so_arm101.tasks  # noqa: F401  (registers Isaac-Dual-Piper-*)
from isaac_so_arm101.teacher_compat import contract as C
from isaac_so_arm101.teacher_compat import left_arm_sources as L
from isaac_so_arm101.teacher_compat.left_state_stats import LeftStateStats
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

EE_BODY_NAME = "right_link6"
COMMAND_NAME = "right_ee_pose"
LEFT_ACTION_TERM = "left_arm_action"
RIGHT_ACTION_TERM = "right_arm_action"

#: STRATEGY §7.2 exit criterion.
EXIT_SUCCESS_RATIO = 0.80
EXIT_MIN_CLEARANCE_M = 0.05


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Loading FROZEN checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    estimator = getattr(env.unwrapped, "dp_target_estimator", None)
    if estimator is None:
        raise RuntimeError(
            f"Task '{args_cli.task}' has no 'dp_target_estimator' obs term — this script only evaluates the "
            "v3 reach-est stack."
        )

    # ---------------------------------------------------------------- P0.1 gate
    # Fail here, loudly, rather than produce a plausible CSV against a drifted contract.
    obs_mgr = env.unwrapped.observation_manager
    C.verify_obs_layout(obs_mgr.active_terms["policy"], obs_mgr.group_obs_term_dim["policy"])
    asset = env.unwrapped.scene["robot"]
    left_term = env.unwrapped.action_manager.get_term(LEFT_ACTION_TERM)
    right_term = env.unwrapped.action_manager.get_term(RIGHT_ACTION_TERM)
    left_joint_ids = left_term._joint_ids
    right_joint_ids = right_term._joint_ids
    C.verify_default_joint_pos(
        asset.data.default_joint_pos[0, left_joint_ids],
        asset.data.default_joint_pos[0, right_joint_ids],
    )
    for term, name, expected in ((left_term, "left", C.ACTION_SCALE_LEFT), (right_term, "right", C.ACTION_SCALE_RIGHT)):
        # JointAction stores a float scale for a scalar cfg and a tensor for a dict cfg.
        raw_scale = term._scale
        scale = float(raw_scale) if isinstance(raw_scale, (int, float)) else float(raw_scale.reshape(-1)[0])
        if abs(scale - expected) > 1e-9:
            raise C.ProvenanceError(f"{name} action scale is {scale}, contract says {expected}")
        # use_default_offset=True means _offset IS the anchor the scale is applied around;
        # checking it directly is stronger than checking default_joint_pos alone.
        if torch.is_tensor(term._offset):
            anchor = C.Q_DEFAULT_LEFT if name == "left" else C.Q_DEFAULT_RIGHT
            expected_off = torch.as_tensor(anchor, dtype=term._offset.dtype, device=term._offset.device)
            if (term._offset[0] - expected_off).abs().max().item() > 1e-6:
                raise C.ProvenanceError(
                    f"{name} action offset {term._offset[0].tolist()} != contract anchor {list(anchor)}"
                )
    print("[INFO] P0.1 contract verified against the live env: obs layout, term dims, anchors, action scales.")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.device)

    ee_body_id = asset.body_names.index(EE_BODY_NAME)
    device = env.device
    n_envs = env.num_envs
    step_dt = env.unwrapped.step_dt
    ep_len_steps = int(env.unwrapped.max_episode_length)
    discard_steps = round(args_cli.discard_s / step_dt)
    final_window_steps = round(args_cli.final_window_s / step_dt)
    final_start_step = ep_len_steps - final_window_steps
    rate_limit = args_cli.rate_limit_rad if args_cli.rate_limit_rad is not None else L.DEPLOY_RATE_LIMIT_RAD_PER_STEP

    # Soft joint limits for the left arm — read from the articulation, never hardcoded.
    soft_limits = asset.data.soft_joint_pos_limits[:, left_joint_ids, :]
    q_min, q_max = soft_limits[..., 0].clone(), soft_limits[..., 1].clone()

    print(
        f"[INFO] step_dt={step_dt:.4f}s | episode={ep_len_steps} steps | envs={n_envs} | "
        f"discard={discard_steps} steps | error window=[{final_start_step}, {ep_len_steps}) | "
        f"rate limit={rate_limit} rad/step"
    )
    if args_cli.burst_visible_steps is not None and args_cli.burst_occluded_steps is not None:
        frac = args_cli.burst_occluded_steps / (args_cli.burst_visible_steps + args_cli.burst_occluded_steps)
        print(f"[INFO] correlated dropout ON: stationary occluded fraction {frac:.2f}")

    def _spoof_slice(name: str) -> slice:
        """Resolve a spoof target to an observation slice.

        Accepts either a term GROUP (``left_proprio``) or a single observation TERM
        (``left_joint_pos_rel``), so a group-level decomposition and a within-group one
        use the same flag and the same code path.
        """
        if name in C.OBS_GROUPS:
            return C.group_slice(name)
        return C.obs_slice(name)

    for _g in args_cli.spoof_obs_groups:
        _spoof_slice(_g)  # raises on an unknown name before any compute is spent
    shadow_mode = args_cli.shadow_left_last_action
    # Own generator: the shuffle must not consume draws from the sim's RNG stream, or the
    # seed-pairing against the completed P0.2 runs would be destroyed.
    shadow_gen = torch.Generator(device=device)
    shadow_gen.manual_seed(args_cli.source_seed)
    if shadow_mode != "none":
        print(
            f"[WARN] MECHANISM DIAGNOSTIC ACTIVE: left_last_action := {shadow_mode}. The "
            "observation handed to v3 is deliberately inconsistent with what drove the arm. "
            "This is NOT a deployable architecture and violates the P0.1 contract by design."
        )

    def q_left() -> torch.Tensor:
        return asset.data.joint_pos[:, left_joint_ids]

    def flat_obs(obs) -> torch.Tensor:
        """The 51-D policy vector. ``RslRlVecEnvWrapper.step`` returns a TensorDict whose
        batch dim is the env count, so indexing it directly slices envs, not features."""
        return obs["policy"] if hasattr(obs, "keys") else obs

    def true_target_and_ee_pos():
        command = env.unwrapped.command_manager.get_command(COMMAND_NAME)
        true_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, command[:, :3])
        return true_pos_w, asset.data.body_pos_w[:, ee_body_id, :]

    # ---------------------------------------------------------------- sources
    def build_sources() -> list[L.LeftArmSource]:
        out: list[L.LeftArmSource] = []
        kw = dict(seed=args_cli.source_seed)
        if "A" in args_cli.conditions:
            out.append(L.TeacherLeftArm(n_envs, device, **kw))
        if "B" in args_cli.conditions:
            for d in args_cli.perturb_list:
                out.append(L.PerturbedTeacherLeftArm(n_envs, device, delta_inf=d, dt=step_dt, **kw))
        if "C" in args_cli.conditions:
            for amp in args_cli.sweep_amp_list:
                out.append(
                    L.ScriptedSweepLeftArm(
                        n_envs, device, amplitude_rad=amp, dt=step_dt, period_s=args_cli.sweep_period_s,
                        joints=tuple(args_cli.sweep_joints), q_min=q_min, q_max=q_max,
                        max_step_rad=rate_limit, **kw,
                    )
                )
        if "D" in args_cli.conditions:
            for sigma in args_cli.ou_sigma_list:
                out.append(
                    L.RandomSearchLeftArm(
                        n_envs, device, sigma_rad=sigma, tau_s=args_cli.ou_tau_s, dt=step_dt,
                        q_min=q_min, q_max=q_max, max_step_rad=rate_limit, **kw,
                    )
                )
        return out

    # ---------------------------------------------------------------- one condition
    def run_condition(source: L.LeftArmSource, reference: np.ndarray | None):
        """Run every episode for one left-arm source. Returns (row, obs_trace)."""
        # Re-seed before each condition so conditions are paired as closely as the
        # dynamics allow (see the docstring caveat on seed- vs trajectory-pairing).
        env.seed(args_cli.seed)
        estimator.cfg.params["noise_std"] = args_cli.noise_std
        estimator.cfg.params["bias_mag"] = args_cli.bias_mag
        estimator.cfg.params["extra_dropout_prob"] = args_cli.extra_dropout_prob
        estimator.cfg.params["burst_mean_visible_steps"] = args_cli.burst_visible_steps
        estimator.cfg.params["burst_mean_occluded_steps"] = args_cli.burst_occluded_steps
        estimator.cfg.params["burst_seed"] = args_cli.source_seed
        estimator.cfg.params["force_visible"] = args_cli.oracle_estimate

        obs, _ = env.reset()
        source.reset(None, q_left())

        # per-env accumulators over the whole run (matching eval_noise_envelope.py)
        final_err_sum = torch.zeros(n_envs, device=device)
        final_count = torch.zeros(n_envs, device=device)
        stale_sum = torch.zeros(n_envs, device=device)
        staleness_sum = torch.zeros(n_envs, device=device)
        stale_count = torch.zeros(n_envs, device=device)

        # per-episode, reset each episode
        max_consec_stale = 0
        consec = torch.zeros(n_envs, device=device)
        acq_flags: list[np.ndarray] = []
        acq_times: list[np.ndarray] = []
        shadow_applied = 0
        q_left_sum = torch.zeros(C.N_ARM_DOF, device=device, dtype=torch.float64)
        q_left_count = 0.0
        record_left = source.condition == "A"
        left_trace = (
            torch.zeros(args_cli.episodes * ep_len_steps, n_envs, C.N_ARM_DOF, device=device)
            if record_left
            else None
        )
        rt_defl_sum, rt_defl_max, rt_speed_sum, rt_n = 0.0, 0.0, 0.0, 0
        spoof_applied = 0
        left_stats = (
            LeftStateStats(
                asset.data.joint_pos_limits[:, left_joint_ids, :],
                asset.data.soft_joint_pos_limits[:, left_joint_ids, :],
            )
            if args_cli.log_left_state
            else None
        )
        clearance_min = float("inf")
        clearance_sum, clearance_count = 0.0, 0
        obs_trace = np.zeros((args_cli.episodes * ep_len_steps, n_envs, C.OBS_DIM), dtype=np.float32)
        group_sq = {g: 0.0 for g in C.OBS_GROUPS}
        group_n = 0
        provenance_checked = 0

        for ep in range(args_cli.episodes):
            if isinstance(source, L.ReplayLeftArm):
                source.set_episode(ep, ep_len_steps)
            source.reset(None, q_left())
            consec.zero_()
            first_acq = torch.full((n_envs,), float("nan"), device=device)

            for local_step in range(ep_len_steps):
                g = ep * ep_len_steps + local_step
                teacher_action = policy(obs)
                left_action = source(local_step, teacher_action[:, C.LEFT_ACTION], q_left())
                executed = C.compose_executed_action(teacher_action, left_action)
                obs, _, dones, _ = env.step(executed)

                valid_mask = dones == 0
                valid = valid_mask.float()

                # P0.1 enforcement. Envs that reset this step have had raw_actions
                # zeroed by ActionTerm.reset, so they are excluded rather than fudged.
                flat = flat_obs(obs)
                # P0.1 enforcement runs on the RAW observation, before any diagnostic
                # substitution: it verifies the PHYSICAL pipeline delivered the external
                # action to the arm, which stays true in every shadow mode.
                if valid_mask.any():
                    C.check_left_provenance(
                        flat[valid_mask],
                        left_action[valid_mask],
                        teacher_left_action=teacher_action[valid_mask][:, C.LEFT_ACTION],
                    )
                    provenance_checked += 1

                # --- mechanism diagnostic: overwrite what the teacher is TOLD ------------
                if shadow_mode != "none":
                    native_left = teacher_action[:, C.LEFT_ACTION]
                    sl = C.obs_slice("left_last_action")
                    if source.condition == "A":
                        # Never modify the control. Instead use it as an alignment assertion:
                        # in condition A the external action IS the native action, so the raw
                        # slot must already equal `native_left` exactly. A non-zero delta here
                        # would mean the native action is being read from the wrong timestep,
                        # which would invalidate the whole diagnostic.
                        if valid_mask.any():
                            drift = (flat[valid_mask][:, sl] - native_left[valid_mask]).abs().max().item()
                            if drift > 1e-6:
                                raise C.ProvenanceError(
                                    "shadow timestep misalignment: on condition A the observation's "
                                    f"left_last_action differs from the native action by {drift:.3e}"
                                )
                    else:
                        if shadow_mode == "native":
                            shadow_vals = native_left
                        else:  # native_shuffled — same marginal distribution, wrong env
                            perm = torch.randperm(n_envs, generator=shadow_gen, device=device)
                            shadow_vals = native_left[perm]
                        new_flat = flat.clone()
                        new_flat[:, sl] = shadow_vals
                        obs = obs.clone()
                        obs["policy"] = new_flat
                        flat = new_flat
                        shadow_applied += 1

                obs_np = flat.detach().cpu().numpy()
                obs_trace[g] = obs_np
                if reference is not None:
                    vmask = valid_mask.detach().cpu().numpy()
                    if vmask.any():
                        diff = obs_np[vmask] - reference[g][vmask]
                        for name in C.OBS_GROUPS:
                            sl = C.group_slice(name)
                            group_sq[name] += float(np.linalg.norm(diff[:, sl], axis=-1).sum())
                        group_n += int(vmask.sum())

                if left_trace is not None:
                    left_trace[g] = left_action.detach()

                # Physical observation, captured BEFORE any spoof: every metric that reports a
                # physical quantity (clearance, left-arm state) must read this, not the rewritten
                # vector, or spoofing inter_arm would silently overwrite the safety number itself.
                flat_physical = flat
                # --- observation spoof: physics unchanged, observation rewritten ----------
                if args_cli.spoof_obs_groups and reference is not None and source.condition != "A":
                    new_flat = flat.clone()
                    ref_step = torch.as_tensor(reference[g], device=device, dtype=new_flat.dtype)
                    for gname in args_cli.spoof_obs_groups:
                        sl = _spoof_slice(gname)
                        new_flat[:, sl] = ref_step[:, sl]
                    obs = obs.clone()
                    obs["policy"] = new_flat
                    flat = new_flat
                    spoof_applied += 1

                if args_cli.log_right_track and valid_mask.any():
                    q_des_r = right_term.processed_actions[valid_mask]
                    q_r = asset.data.joint_pos[:, right_joint_ids][valid_mask]
                    defl = (q_des_r - q_r).norm(dim=-1)
                    rt_defl_sum += float(defl.sum())
                    rt_defl_max = max(rt_defl_max, float(defl.max()))
                    rt_speed_sum += float(asset.data.joint_vel[:, right_joint_ids][valid_mask].norm(dim=-1).sum())
                    rt_n += int(valid_mask.sum())

                if left_stats is not None:
                    left_stats.update(q_left(), valid_mask)
                if valid_mask.any():
                    q_left_sum += q_left()[valid_mask].double().sum(dim=0)
                    q_left_count += float(valid_mask.sum())

                # safety / clearance, as the teacher itself sees it (obs dim 43)
                clear = flat_physical[:, C.obs_slice("inter_arm_min_distance")].squeeze(-1)
                if valid_mask.any():
                    clearance_min = min(clearance_min, float(clear[valid_mask].min()))
                    clearance_sum += float((clear * valid).sum())
                    clearance_count += int(valid_mask.sum())

                # acquisition (estimator state, per episode)
                acquired = estimator._acquired
                newly = acquired & torch.isnan(first_acq) & valid_mask
                first_acq = torch.where(newly, torch.full_like(first_acq, local_step * step_dt), first_acq)

                if local_step >= discard_steps:
                    is_stale = (estimator.output_staleness > 0).float()
                    stale_sum += valid * is_stale
                    staleness_sum += valid * estimator.output_staleness
                    stale_count += valid
                    consec = torch.where(is_stale.bool() & valid_mask, consec + 1, torch.zeros_like(consec))
                    max_consec_stale = max(max_consec_stale, int(consec.max()))

                if local_step >= final_start_step:
                    true_pos_w, ee_pos_w = true_target_and_ee_pos()
                    final_err_sum += valid * (true_pos_w - ee_pos_w).norm(dim=-1)
                    final_count += valid

            acq_flags.append((~torch.isnan(first_acq)).detach().cpu().numpy())
            acq_times.append(first_acq.detach().cpu().numpy())

        err = (final_err_sum / final_count.clamp(min=1)).cpu().numpy()
        stale_frac = (stale_sum / stale_count.clamp(min=1)).cpu().numpy()
        staleness_mean = (staleness_sum / stale_count.clamp(min=1)).cpu().numpy()
        acq_flat = np.concatenate(acq_flags)
        t_flat = np.concatenate(acq_times)

        row = {
            "condition": source.condition,
            "label": source.label,
            "mean_error_true": float(err.mean()),
            "median_error_true": float(np.median(err)),
            "p95_error_true": float(np.percentile(err, 95)),
            "success_at_3cm": float((err < 0.03).mean()),
            "success_at_5cm": float((err < 0.05).mean()),
            "stale_frac": float(stale_frac.mean()),
            "mean_staleness_steps": float(staleness_mean.mean()),
            "max_consec_stale_steps": int(max_consec_stale),
            "acq_frac": float(acq_flat.mean()),
            "t_first_acq_s": float(np.nanmean(t_flat)) if acq_flat.any() else float("nan"),
            "inter_arm_min_m": float(clearance_min),
            "inter_arm_mean_m": float(clearance_sum / max(clearance_count, 1)),
            "provenance_steps_checked": provenance_checked,
        }
        row["oracle_estimate"] = int(args_cli.oracle_estimate)
        row["shadow_left_last_action"] = shadow_mode
        row["shadow_steps_applied"] = shadow_applied
        row["spoof_obs_groups"] = "+".join(args_cli.spoof_obs_groups) if args_cli.spoof_obs_groups else "none"
        row["spoof_steps_applied"] = spoof_applied
        if args_cli.log_right_track:
            row["right_deflection_mean_rad"] = rt_defl_sum / max(rt_n, 1)
            row["right_deflection_max_rad"] = rt_defl_max
            row["right_joint_speed_mean_rad_s"] = rt_speed_sum / max(rt_n, 1)
        row.update(source.params)
        for name in C.OBS_GROUPS:
            row[f"obs_l2_{name}"] = float(group_sq[name] / group_n) if group_n else 0.0
        if left_trace is not None:
            ref_state["left_action_trace"] = left_trace
        if source.condition == "A" and q_left_count > 0:
            # Condition E is built from this: the control's own measured posture, captured
            # per-seed in the same process rather than hardcoded from an earlier run.
            ref_state["mean_q_left"] = (q_left_sum / q_left_count).float()
        if left_stats is not None:
            left_state_rows.extend(
                dict(condition=source.condition, label=source.label, **r) for r in left_stats.summary()
            )
        return row, obs_trace

    def print_row(row: dict):
        print(
            f"{row['label']:>22s} | err mean/med/p95 = "
            f"{row['mean_error_true']*100:5.2f}/{row['median_error_true']*100:5.2f}/"
            f"{row['p95_error_true']*100:5.2f} cm | succ@3cm={row['success_at_3cm']:.3f} "
            f"succ@5cm={row['success_at_5cm']:.3f} | stale={row['stale_frac']:.2f} "
            f"(max run {row['max_consec_stale_steps']:3d}) | acq={row['acq_frac']:.2f} "
            f"@{row['t_first_acq_s']:.2f}s | clear min/mean = "
            f"{row['inter_arm_min_m']:.3f}/{row['inter_arm_mean_m']:.3f} m"
        )

    left_state_rows: list[dict] = []
    ref_state: dict[str, torch.Tensor] = {}
    sources = build_sources()
    if not sources or sources[0].condition != "A":
        raise SystemExit(
            "Condition A must be present and first: it is the control, the baseline the other "
            "conditions are scored against, and the reference for the observation-consistency columns."
        )
    for s in sources:
        if isinstance(s, L.ScriptedSweepLeftArm) and not s.is_rate_feasible:
            print(
                f"[WARN] {s.label}: peak speed {s.max_speed_rad_per_step:.5f} rad/step exceeds the "
                f"{s.max_step_rad} limit — the sweep is clipped to a triangle wave and will NOT reach "
                f"the nominal amplitude. Minimum feasible period is "
                f"{s.min_feasible_period_s(s.amplitude_rad, s.dt, s.max_step_rad):.1f}s."
            )

    rows = []
    with torch.inference_mode():
        print(f"[INFO] Condition A (control) — {args_cli.episodes} episodes ...")
        row_a, reference = run_condition(sources[0], None)
        print_row(row_a)

        # The strict baseline check only applies when the estimator is at TRAINING
        # conditions. Under correlated dropout the control is SUPPOSED to degrade — that
        # degradation is the sustained-staleness measurement — so enforcing the nominal
        # baseline there would reject the experiment for succeeding. The catastrophic
        # floor stays unconditional: a checkpoint or obs-ordering fault shows up as a
        # 10 cm+ error in any estimator configuration.
        at_training_conditions = (
            not args_cli.oracle_estimate
            and args_cli.burst_visible_steps is None
            and args_cli.burst_occluded_steps is None
            and args_cli.extra_dropout_prob == 0.0
            and abs(args_cli.noise_std - 0.01) < 1e-9
            and abs(args_cli.bias_mag - 0.01) < 1e-9
        )
        if row_a["mean_error_true"] > 0.10:
            print(
                "[ERROR] Control row is catastrophically bad (mean error > 10 cm) in every "
                "estimator configuration. Likely a checkpoint or obs-ordering problem. Stopping "
                "WITHOUT running the other conditions."
            )
            env.close()
            return
        if at_training_conditions and row_a["success_at_3cm"] <= 0.85:
            print(
                "[ERROR] Control row is broken at TRAINING conditions (expected mean error in the "
                "1-2.5 cm band and success@3cm > 0.85, matching noise_envelope_results.csv). "
                "Stopping WITHOUT running the other conditions."
            )
            env.close()
            return
        if not at_training_conditions:
            print(
                "[INFO] Estimator is not at training conditions, so the control is not required to "
                "reproduce the CSV baseline. Condition A's row here IS the measurement of how the "
                "frozen teacher behaves under this estimator configuration."
            )
        rows.append(row_a)

        if "R" in args_cli.conditions:
            if "left_action_trace" not in ref_state:
                raise SystemExit("condition R needs condition A's recorded action trace")
            sources.append(
                L.ReplayLeftArm(n_envs, device, trace=ref_state["left_action_trace"], seed=args_cli.source_seed)
            )
            print("[INFO] condition R built: replaying condition A's own recorded left-action trace")

        if "E" in args_cli.conditions:
            if "mean_q_left" not in ref_state:
                raise SystemExit("condition E needs condition A's measured posture, which was not captured")
            amp = args_cli.sweep_amp_list[0]
            period = (
                args_cli.sweep_period_s
                if args_cli.sweep_period_s is not None
                else L.ScriptedSweepLeftArm.min_feasible_period_s(amp, step_dt, rate_limit)
            )
            hard = asset.data.joint_pos_limits[:, left_joint_ids, :]
            sources.append(
                L.InDistributionSweepLeftArm(
                    n_envs, device,
                    hold_targets=ref_state["mean_q_left"],
                    swept_joint=int(args_cli.sweep_joints[0]),
                    amplitude_rad=amp, period_s=period, dt=step_dt,
                    q_min_hard=hard[..., 0].clone(), q_max_hard=hard[..., 1].clone(),
                    seed=args_cli.source_seed,
                )
            )
            print(
                "[INFO] condition E built from A's measured posture: "
                + ", ".join(f"j{i+1}={v:+.3f}" for i, v in enumerate(ref_state["mean_q_left"].tolist()))
                + f" | j{int(args_cli.sweep_joints[0])+1} swept +/-{amp} rad at T={period:.3f}s, "
                "no rate limit, hard-limit clamp (see InDistributionSweepLeftArm docstring)"
            )

        for i, source in enumerate(sources[1:], start=1):
            print(f"[{i}/{len(sources)-1}] {source.label} ...")
            row, _ = run_condition(source, reference)
            print_row(row)
            rows.append(row)

    # ---------------------------------------------------------------- verdict
    print("\n=== P0.2 results ===")
    for row in rows:
        print_row(row)

    print("\n=== Observation divergence from condition A (mean L2 per step, by term group) ===")
    for row in rows[1:]:
        parts = " ".join(f"{g}={row[f'obs_l2_{g}']:.3f}" for g in C.OBS_GROUPS)
        print(f"{row['label']:>22s} | {parts}")

    print("\n=== §7.2 exit criterion ===")
    if args_cli.oracle_estimate:
        print(
            "MODE: oracle estimate (FOV cone bypassed). A failure here CANNOT be blamed on the "
            "camera pointing away — it is evidence of a coupling between v3's right-arm output "
            "and its own left-arm action."
        )
    else:
        print(
            "MODE: normal estimate. A failure here is ambiguous: an externally driven left arm "
            "that never points the camera at the target leaves the estimate pinned at the "
            "fabricated prior (STRATEGY §2.4), and the right arm reaches THAT. Re-run with "
            "--oracle_estimate before drawing any architecture conclusion."
        )
    base = row_a["success_at_3cm"]
    print(f"control (A) success_at_3cm = {base:.3f}; bar for other conditions = {EXIT_SUCCESS_RATIO*base:.3f}")
    for row in rows[1:]:
        ok_succ = row["success_at_3cm"] >= EXIT_SUCCESS_RATIO * base
        ok_clear = row["inter_arm_min_m"] >= EXIT_MIN_CLEARANCE_M
        print(
            f"  {row['label']:>22s}: succ {row['success_at_3cm']:.3f} {'OK ' if ok_succ else 'FAIL'} | "
            f"clearance {row['inter_arm_min_m']:.3f} m {'OK ' if ok_clear else 'FAIL'}"
        )
    print(
        "\nInterpretation guide (STRATEGY §20.4): if condition C collapses while A holds its "
        "baseline, v3's right-arm policy is coupled to its own left-arm output through the shared "
        "trunk and Architecture B is rejected. Condition B should degrade monotonically, without a "
        "cliff, for a tolerance budget to be stateable."
    )

    fieldnames: list[str] = []
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(args_cli.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[INFO] Wrote {len(rows)} rows to {args_cli.out}")

    if left_state_rows:
        ls_path = f"{args_cli.out}.leftstate.csv"
        flat_rows = []
        for r in left_state_rows:
            r = dict(r)
            hist = r.pop("hist")
            r.update({f"hist_bin_{i:02d}": v for i, v in enumerate(hist)})
            flat_rows.append(r)
        with open(ls_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"[INFO] Wrote {len(flat_rows)} left-arm state rows to {ls_path}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
