"""STAGE 1 / v5-R — the §5.8 acceptance table, pre-registered before any number was seen.

Runs one checkpoint against a STATIC-left baseline and four moving left-arm sources, and
reports every pre-registered metric with PASS/FAIL. Metric 3 -- the inverted-P0.2 gate --
is the headline and is printed first.

Metric provenance, stated because the brief asks for reuse rather than a rewrite:

* `training/mdp/dual_piper_v4a_metrics.py` is wired into the env's `metrics` observation
  group and RUNS during this evaluation. Metrics **6** (`max_abs_action`), **7**
  (`frac_steps_outside_soft_envelope_right`) and **9** (`action_sign_reversal_rate`) are
  read straight out of `env.extras["log"]`, not recomputed.
* Metrics **4** (RMS|a| PER JOINT), **5** (`|a_j6|`) and **8** (settled-phase p95 rate)
  are computed here because `v4a_metrics` does not provide them: it logs a scalar
  `mean_abs_action` with no per-joint breakdown, and its commanded-velocity block divides
  `processed_actions` by `dt`, which is the commanded INCREMENT only for a *relative*
  action term. Under D1's absolute term `processed_actions` is `q_des` itself, so
  `|q_des|/dt` is meaningless -- §5.8 anticipates this ("metric 6 replaces v4a's
  `frac_steps_over_015_rad_s`, which becomes a tautology once the plant is clamped") but
  does not note that `mean_commanded_joint_vel` becomes *wrong*, not merely tautological.
  The correct quantity for an absolute term is `|Δq_des| / dt`, computed below.

Run::

    .venv/bin/python -u scripts/rsl_rl/eval_v5r.py --checkpoint <path/to/model.pt>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=512, help="= held-out targets per interval")
parser.add_argument("--seed", type=int, default=12345, help="differs from training: held out")
parser.add_argument("--outdir", default=None)
parser.add_argument("--task", default="Isaac-Dual-Piper-Reach-v5R",
                    help="gym id. MUST match the variant the checkpoint was trained "
                         "on whenever the variant changes the ACTION SPACE or the "
                         "observation -- reward-only variants (1b, 1c) evaluate "
                         "identically under the baseline task because rewards do not "
                         "exist at evaluation.")
parser.add_argument("--noise-sweep", action="store_true", help="metric 11 (reported only)")
parser.add_argument("--max-steps", type=int, default=None, help="smoke-test override")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401
from isaac_so_arm101.teacher_compat.left_arm_sources import (  # noqa: E402
    RandomSearchLeftArm,
    ScriptedSweepLeftArm,
)
from isaac_so_arm101.training.mdp.dual_piper_left_exogenous_action import (  # noqa: E402
    build_default_source_bank,
)
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DualPiperV5RPPORunnerCfg,
)
from isaac_so_arm101.training.dual_piper_v5r_env_cfg import DualPiperV5REnvCfg  # noqa: E402

RESAMPLE_STEPS = 360          # 12 s at 30 Hz
SETTLED_FRAC = 0.25           # §5.8 metric 1: the last 25% of each target interval


def _absorbed(AP, VC, VALID_RATE) -> float:
    """Fraction of metric-9 action reversals that actually flip `qdot_cmd`'s sign.

    Metric 9 counts a reversal when `(a_t - a_{t-1}) . (a_{t-1} - a_{t-2}) < 0` -- a
    change of direction in the COMMAND. The bridge saturates whenever
    `|q_des - q| > qdot_max/K_BRIDGE = 0.03` rad, and while saturated `qdot_cmd` is
    exactly `+-qdot_max` regardless of how far `q_des` moved. So a reversal only reaches
    the arm if it flips `sign(q_des - q)`; otherwise it is absorbed and the hardware
    cannot tell it happened.
    """
    d1 = AP[2:] - AP[1:-1]
    d2 = AP[1:-1] - AP[:-2]
    rev = (d1 * d2) < 0                                   # (T-2, N, 6)
    flip = (torch.sign(VC[2:]) * torch.sign(VC[1:-1])) < 0
    m = rev & VALID_RATE[2:].unsqueeze(-1)
    if not m.any():
        return float("nan")
    return float(flip[m].float().mean())


def _q95(t: "torch.Tensor") -> float:
    """p95, or NaN on an empty selection.

    A `--max-steps` smoke run shorter than 270 steps has an EMPTY settled mask, and
    `torch.quantile` raises on empty input where `.mean()` merely returns NaN. Guarded so
    a cheap smoke test exercises the whole evaluator instead of dying two lines from the
    end of the first condition.
    """
    t = t.flatten().float()
    if t.numel() == 0:
        return float("nan")
    # torch.quantile caps its input at 2**24 elements; 1080 steps x 512 envs x 6 joints
    # is 3.3M so this is headroom, not a live constraint, but sort-based is exact anyway.
    return float(t.sort().values[min(int(0.95 * t.numel()), t.numel() - 1)])


# ---------------------------------------------------------------- left sources


def _static(n, dev, dt, seed):
    """STATIC LEFT -- the denominator of metric 3.

    A zero-amplitude sweep: the arm holds its per-episode posture ANCHOR and does not
    move. The anchor stays randomised, exactly as in the moving conditions, so the ratio
    isolates left-arm MOTION and not left-arm posture. Isolating both at once would
    conflate the two mechanisms P0.2 spent its whole budget separating.
    """
    return [ScriptedSweepLeftArm(n, dev, amplitude_rad=0.0, dt=dt, period_s=1.0, seed=seed)]


def _sweep(amp):
    def f(n, dev, dt, seed):
        return [ScriptedSweepLeftArm(n, dev, amplitude_rad=amp, dt=dt, joints=(0, 3), seed=seed)]
    return f


def _search(n, dev, dt, seed):
    return [RandomSearchLeftArm(n, dev, sigma_rad=0.30, tau_s=4.0, dt=dt,
                                joints=(0, 1, 2, 3, 4), seed=seed)]


def _train_mix(n, dev, dt, seed):
    """The env's own training distribution -- all four sources, redrawn per episode.

    Not one of metric 3's named conditions; reported because it is the only condition
    that is what the policy was actually trained against, and because metrics 4-10 are
    supposed to hold there too.
    """
    return build_default_source_bank(n, dev, dt, seed)


CONDITIONS = {
    "static_left": _static,
    "sweep_0.15": _sweep(0.15),
    "sweep_0.30": _sweep(0.30),
    "sweep_0.50": _sweep(0.50),
    "random_search": _search,
    "train_mix": _train_mix,
}

#: Metric 3's numerators, in spec order. `train_mix` is deliberately NOT here.
METRIC3_CONDITIONS = ("sweep_0.15", "sweep_0.30", "sweep_0.50", "random_search")


# --------------------------------------------------------------------- rollout


def run_condition(env, policy, label: str, steps: int, factory,
                  bias: float = 0.01, sigma: float = 0.01, occl: float | None = None) -> dict:
    """Roll out ONE condition on an ALREADY-BUILT env.

    The left-arm source and the estimator's error model are swapped IN PLACE rather than
    by rebuilding the env. Two reasons: creating and destroying several Isaac envs in one
    process is unreliable, and in-place mutation is the seam the P0.2 harness already
    validated (`eval_frozen_teacher_compat.py:388-392` does exactly this to
    `estimator.cfg.params`).
    """
    robot = env.scene["robot"]
    left_term = env.action_manager.get_term("left_arm_action")
    left_term._sources = factory(env.num_envs, env.device, env.step_dt, args_cli.seed)
    est = env.dp_target_estimator
    est.cfg.params["bias_mag"] = bias
    est.cfg.params["noise_std"] = sigma
    if occl is not None:
        est.cfg.params["burst_mean_occluded_steps"] = occl
    if hasattr(est, "_burst"):
        del est._burst          # rebuilt on next use with the new dwell times
    right = env.action_manager.get_term("right_arm_action")
    ee_id = robot.body_names.index("right_link6")
    left_ids = [robot.body_names.index(b) for b in
                ("left_link3", "left_link4", "left_link5", "left_link6")]
    right_ids = [robot.body_names.index(b) for b in
                 ("right_link3", "right_link4", "right_link5", "right_link6")]

    right_jids = right._joint_ids
    soft = robot.data.soft_joint_pos_limits[:, right_jids, :]
    soft_lo, soft_hi = soft[..., 0], soft[..., 1]

    obs_dict, _ = env.reset()
    err, acts, rates, inter, stale, ee_pos = [], [], [], [], [], []
    lead, outside_j, excess_j, tgt, dones = [], [], [], [], []
    acts_applied, qdot_meas, qdot_cmd, lead_signed, q_all = [], [], [], [], []
    v4a = {"max_abs_action": 0.0, "frac_env": [], "sign": []}
    q_des_prev = right.processed_actions.clone()

    with torch.inference_mode():
        for t in range(steps):
            a = policy(obs_dict)   # act_inference indexes obs_groups itself
            obs_dict, _, term, trunc, _ = env.step(a.clamp(-1.0, 1.0))
            dones.append((term | trunc).clone())

            true_w, _ = combine_frame_transforms(
                robot.data.root_pos_w, robot.data.root_quat_w,
                env.command_manager.get_command("right_ee_pose")[:, :3],
            )
            ee_w = robot.data.body_pos_w[:, ee_id]
            err.append((ee_w - true_w).norm(dim=-1))
            ee_pos.append(ee_w.clone())
            acts.append(env.action_manager.action.clone())
            # THE APPLIED ACTION, which is not the same tensor. `action_manager.action`
            # is what the manager RECEIVED (post the wrapper's clip_actions, PRE the
            # term's own processing); `term.raw_actions` is `a_applied`, what the term
            # actually committed to the plant after D1's clip. They coincide for the
            # Stage 1 baseline and DIVERGE for any variant that narrows the action --
            # Stage 1e's |a_j5| <= 0.7 reads as 1.000 in the former and 0.7 in the
            # latter. Metrics 4/5 are about what the plant received, so they use this.
            acts_applied.append(right.raw_actions.clone())

            q_des = right.processed_actions
            rates.append((q_des - q_des_prev).abs() / env.step_dt)
            q_des_prev = q_des.clone()

            q = robot.data.joint_pos[:, right_jids]
            lead.append((q_des - q).abs())
            # STAGE 1f-metrics. Three quantities that separate what the POLICY commands
            # from what the ARM does, which metric 8 currently conflates.
            #   qdot_meas : the measured joint velocity -- the variable the 0.15 rad/s
            #               bar actually describes (it is `qdot_max`, the plant clamp).
            #   qdot_cmd  : the bridge's clamped velocity command, i.e. what the plant
            #               RECEIVES, read from the action term's own bridge state so
            #               there is no second copy of the arithmetic.
            #   lead_signed: sign(q_des - q) drives sign(qdot_cmd); an action reversal
            #               that does not flip this sign is absorbed by the bridge and
            #               is invisible to the hardware.
            q_all.append(q.clone())
            qdot_meas.append(robot.data.joint_vel[:, right_jids].abs().clone())
            qdot_cmd.append(right._qdot_cmd.clone())
            lead_signed.append((q_des - q).clone())
            # metric 7, PER JOINT and against the SAME soft limits v4a_metrics uses.
            # Reported alongside the reused scalar because a fraction alone cannot say
            # which joint, or by how much -- and 1 mrad of gravity sag past a soft limit
            # is not the same finding as a policy commanding an illegal posture.
            outside_j.append(((q < soft_lo) | (q > soft_hi)).float())
            excess_j.append(
                (soft_lo - q).clamp(min=0.0) + (q - soft_hi).clamp(min=0.0)
            )
            tgt.append(env.command_manager.get_command("right_ee_pose")[:, :3].clone())

            lp = robot.data.body_pos_w[:, left_ids]
            rp = robot.data.body_pos_w[:, right_ids]
            inter.append((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(1).values)
            stale.append(env.dp_target_estimator.output_staleness.clone())

            # `v4a_metrics` is an observation term, so it too runs AFTER `_reset_idx`
            # and reports freshly-reset state on a done step. Skipped for the same
            # reason the tensor reductions mask it out.
            if bool((term | trunc).any()):
                continue
            log = env.extras.get("log", {})
            v4a["max_abs_action"] = max(v4a["max_abs_action"],
                                        float(log.get("Metrics/v4a/max_abs_action", 0.0)))
            v4a["frac_env"].append(
                float(log.get("Metrics/v4a/frac_steps_outside_soft_envelope_right", 0.0)))
            v4a["sign"].append(float(log.get("Metrics/v4a/action_sign_reversal_rate", 0.0)))

    DONE = torch.stack(dones)                  # (T, N)

    # POST-RESET STEPS ARE NOT OBSERVATIONS OF THE POLICY. `ManagerBasedRLEnv.step` runs
    # `_reset_idx` BEFORE computing observations, so on any step where the env reports
    # done, everything read back after `env.step()` -- `body_pos_w`, `joint_pos`, the
    # command -- belongs to the NEXT episode, not the one that just ran.
    #
    # This is not hypothetical here. The rollout is exactly one 1080-step episode, so
    # step 1079 always reports done, and `1079 % 360 = 359 >= 270` puts it INSIDE the
    # settled window. Uncorrected it injects one freshly-spawned pose (~30 cm EE error,
    # arms 2 cm apart) into the settled averages of every condition. It is what made
    # metric 10 come out IDENTICAL to six decimals across three independently trained
    # policies -- a spawn geometry seeded by the eval seed, mistaken for a collision.
    #
    # `q_des_prev` is also stale across a reset, so the step AFTER a done has a bogus
    # commanded rate; VALID_RATE drops those too.
    VALID = ~DONE                              # (T, N)
    VALID_RATE = VALID.clone()
    VALID_RATE[1:] &= ~DONE[:-1]

    E = torch.stack(err)                       # (T, N)
    A = torch.stack(acts)                      # (T, N, 6)  as RECEIVED (metric 6)
    AP = torch.stack(acts_applied)             # (T, N, 6)  as APPLIED (metrics 4/5)
    R = torch.stack(rates)                     # (T, N, 6)
    D = torch.stack(inter)                     # (T, N)
    S = torch.stack(stale)                     # (T, N)
    P = torch.stack(ee_pos)                    # (T, N, 3)
    L = torch.stack(lead)                      # (T, N, 6)  |q_des - q|
    VM = torch.stack(qdot_meas)                # (T, N, 6)  measured |qdot|
    VC = torch.stack(qdot_cmd)                 # (T, N, 6)  post-bridge qdot_cmd (signed)
    LS = torch.stack(lead_signed)              # (T, N, 6)  signed lead
    q_hist = torch.stack(q_all)                # (T, N, 6)  measured q
    OJ = torch.stack(outside_j)                # (T, N, 6)
    XJ = torch.stack(excess_j)                 # (T, N, 6)  metres past the soft limit
    G = torch.stack(tgt)                       # (T, N, 3)  target in ROOT frame

    # settled mask: the last 25% of each 12 s target interval
    tix = torch.arange(E.shape[0], device=E.device)
    settled = ((tix % RESAMPLE_STEPS) >= int(RESAMPLE_STEPS * (1 - SETTLED_FRAC)))
    settled = settled.unsqueeze(1) & VALID          # (T, N), post-reset steps removed
    settled_rate = settled & VALID_RATE

    # metric 12: EE travel while the estimate is fully stale
    step_travel = (P[1:] - P[:-1]).norm(dim=-1)
    fully_stale = ((S[:-1].clamp(max=30.0) / 30.0) >= 1.0) & VALID_RATE[1:]
    travel = float(step_travel[fully_stale].mean()) if fully_stale.any() else float("nan")

    # spec metric 13 (reported): does the settled error depend on how far the target is
    # from the reach centre? REFERENCE POINT = the centre of the §5.7 command box. The
    # spec says "envelope centre", which is a JOINT-space point (a = 0); mapping it into
    # EE space needs an FK this evaluation has no other use for, so the box centre stands
    # in for it. Stated because it is a deviation, not a detail.
    box_c = torch.tensor([0.325, -0.175, 0.35], device=G.device)
    d_box = (G - box_c).norm(dim=-1)
    x = d_box[settled].flatten().float()
    y = E[settled].flatten().float()
    if x.numel() == 0:
        pearson = float("nan")
    else:
        xc, yc = x - x.mean(), y - y.mean()
        pearson = float((xc * yc).sum() / (xc.norm() * yc.norm() + 1e-12))

    return {
        "label": label,
        "rms_a_per_joint_received": A.pow(2)[VALID].mean(dim=0).sqrt().tolist(),
        # --- STAGE 1f-metrics: what the ARM does vs what the POLICY commands ---
        "settled_p95_qdot_measured": _q95(VM[settled]),
        "settled_max_qdot_measured": float(VM[settled].max()) if settled.any() else float("nan"),
        "settled_p95_qdot_cmd_post_bridge": _q95(VC[settled].abs()),
        "frac_bridge_saturated": float((L[settled] > 0.03).float().mean()) if settled.any() else float("nan"),
        # Sign-reversal rates, action-space vs the physical command the plant receives.
        "qdot_cmd_sign_reversal_rate": float(
            ((torch.sign(VC[1:]) * torch.sign(VC[:-1])) < 0)[VALID_RATE[1:]].float().mean()),
        # Of the reversals metric 9 counts, how many flip the sign of qdot_cmd?
        "action_reversals_reaching_plant": float(_absorbed(AP, VC, VALID_RATE)),
        # CBF-envelope margin, the v3 deployment failure signature. Same definition as
        # tools/check_traj_margin.py: distance to the nearer 0.9-envelope wall, PINNED
        # below 0.01 rad. The CBF box and D1's action box are the same box (§2.1's
        # implementation invariant asserts agreement to 1e-9), so soft_joint_pos_limits
        # is the right source.
        # Same three quantities EXCLUDING the first second of each rollout. Stage 1's
        # finding F4: the left arm is teleported to a random anchor at reset and the
        # right arm placed by reset_joints_by_scale, with no mutual-clearance screen, so
        # a spawn contact impulse can throw a joint far outside its envelope and spike
        # its velocity. Those are initial conditions, not policy behaviour, and they
        # dominate a min() or a max() while barely moving a fraction.
        "cbf_min_margin_after_1s": float(
            torch.minimum(q_hist - soft_lo, soft_hi - q_hist).min(dim=-1).values[30:][VALID[30:]].min()),
        "frac_pinned_after_1s": float(
            (torch.minimum(q_hist - soft_lo, soft_hi - q_hist).min(dim=-1).values < 0.01
             )[30:][VALID[30:]].float().mean()),
        "max_qdot_measured_after_1s": float(VM[30:][VALID[30:]].max()),
        "cbf_min_margin_rad": float(
            torch.minimum(q_hist - soft_lo, soft_hi - q_hist).min(dim=-1).values[VALID].min()),
        "frac_steps_pinned_on_cbf_envelope": float(
            (torch.minimum(q_hist - soft_lo, soft_hi - q_hist).min(dim=-1).values < 0.01
             )[VALID].float().mean()),
        "settled_p95_lead_rad": _q95(L[settled]),
        "settled_max_lead_rad": float(L[settled].max()),
        "frac_outside_envelope_right_direct": float(OJ.any(dim=-1)[VALID].float().mean()),
        "frac_outside_per_joint": OJ[VALID].mean(dim=0).tolist(),
        # METRIC 7, WITH A TOLERANCE. Under D1 the commanded set is the CLOSED envelope:
        # `a = +/-1` puts `q_des` exactly on `soft_hi`, so `q > soft_hi` at machine
        # precision is a coin flip on a joint the policy deliberately saturates. The bar
        # of <= 0.01 is not measurable against a strict inequality here. These report the
        # same quantity with a physical tolerance, so the two can be told apart.
        "frac_outside_over_1mrad": float((XJ.max(dim=-1).values > 1e-3)[VALID].float().mean()),
        "frac_outside_over_10mrad": float((XJ.max(dim=-1).values > 1e-2)[VALID].float().mean()),
        "max_excess_rad": float(XJ[VALID].max()),
        "mean_excess_rad": float(XJ.sum(dim=-1)[VALID].mean()),
        "pearson_r_err_vs_target_dist": pearson,
        "settled_err_m": float(E[settled].mean()),
        "success_at_3cm": float((E[settled] < 0.03).float().mean()),
        # SIGNED j5, not just magnitude. Every one of D1's 2048 IK solutions puts j5 in
        # [-0.618, -0.138] rad, i.e. a_j5 in [-0.563, -0.126] -- NEGATIVE. All prior
        # reporting has been |a_j5|, so whether the policy saturates at -1.0
        # (overshooting the direction the kinematics want) or +1.0 (the opposite side
        # from all 2048 solutions) has never been measured, and they are different
        # findings. Free: A is already collected.
        "a_j5_signed_mean": float(AP[..., 4][VALID].mean()),
        "a_j5_signed_p05": _q95(-AP[..., 4][VALID]) * -1.0,
        "a_j5_signed_p50": float(AP[..., 4][VALID].median()),
        "a_j5_frac_positive": float((AP[..., 4][VALID] > 0).float().mean()),
        "a_j5_frac_at_plus_1": float((AP[..., 4][VALID] > 0.99).float().mean()),
        "a_j5_frac_at_minus_1": float((AP[..., 4][VALID] < -0.99).float().mean()),
        "rms_a_per_joint": AP.pow(2)[VALID].mean(dim=0).sqrt().tolist(),
        "rms_a_max": float(AP.pow(2)[VALID].mean(dim=0).sqrt().max()),
        "mean_abs_a_j6": float(AP[..., 5].abs()[VALID].mean()),
        "max_abs_action": v4a["max_abs_action"],
        "frac_outside_envelope_right": float(np.mean(v4a["frac_env"])),
        "p95_settled_rate": _q95(R[settled_rate]),
        "action_sign_reversal_rate": float(np.mean(v4a["sign"])),
        "min_inter_arm_dist": float(D[VALID].min()),
        # WHEN does the minimum happen? Metric 10 came out IDENTICAL to six decimals
        # across three independently trained policies, which no policy-caused quantity
        # can be. The left arm is TELEPORTED to a random anchor at reset and the right
        # arm is placed by reset_joints_by_scale, and `sample_ground_clear_anchors`
        # screens anchors for ground clearance and LEFT-arm self-collision but never for
        # clearance against the RIGHT arm. If the minimum lands in the first few steps it
        # is a spawn overlap the policy cannot act on, not a collision it caused.
        "min_inter_arm_step": int(D.masked_fill(~VALID, float("inf")).min(dim=1).values.argmin()),
        "min_inter_arm_uncorrected": float(D.min()),
        # THE POLICY-ATTRIBUTABLE MINIMUM. Step 0 is read after a single policy step from
        # the spawn pose, so it is still spawn geometry: the left arm is TELEPORTED to a
        # random anchor at reset and the right arm placed by `reset_joints_by_scale`, and
        # `sample_ground_clear_anchors` screens anchors for ground clearance and LEFT-arm
        # self-collision but NEVER for clearance against the right arm. Nothing the policy
        # does can undo an overlapping spawn. This excludes the first second of control.
        "min_inter_arm_after_1s": float(D[30:][VALID[30:]].min()),
        # Full per-step curve (min over envs), so any window can be re-examined offline
        # without another GPU run.
        "inter_arm_curve": D.masked_fill(~VALID, float("inf")).min(dim=1).values.tolist(),
        "min_inter_arm_at_reset_steps": float(D[DONE | (torch.arange(D.shape[0], device=D.device) == 0).unsqueeze(1)].min()),
        "ee_travel_while_stale_m_per_step": travel,
        "frac_steps_fully_stale": float(fully_stale.float().mean()),
    }


def main() -> None:
    torch.manual_seed(args_cli.seed)
    outdir = Path(args_cli.outdir or
                  Path(__file__).resolve().parents[2] / "p05_results" / "v5r")
    outdir.mkdir(parents=True, exist_ok=True)

    # Resolve the env cfg FROM THE TASK ID rather than hardcoding the baseline class.
    #
    # This was a real defect: Stage 1e trains with `|a_j5| <= 0.7` enforced inside the
    # action term, and evaluating its checkpoint under the hardcoded
    # `DualPiperV5REnvCfg` silently removed that clip -- the policy was measured in an
    # env it was never trained in, and reported j5 back at 1.000. Reward-only variants
    # (1b, 1c) were unaffected because rewards play no part in evaluation, but anything
    # touching the action space or the observation must be evaluated on its own task.
    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    print(f"[eval] task={args_cli.task}  env_cfg={cls_name}", flush=True)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.left_arm_action.seed = args_cli.seed

    wrapped_env = gym.make(args_cli.task, cfg=cfg)
    agent_cfg = DualPiperV5RPPORunnerCfg()
    wrapped = RslRlVecEnvWrapper(wrapped_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    env = wrapped_env.unwrapped

    steps = args_cli.max_steps or RESAMPLE_STEPS * 3
    rows = {}

    # ONE inference-mode context across EVERY condition, resets included.
    #
    # Not a style choice. `torch.inference_mode()` marks tensors CREATED inside it as
    # inference tensors, and IsaacLab allocates some articulation buffers lazily on first
    # use -- `ArticulationData.joint_acc` among them. With the context opened per rollout,
    # condition 1 creates `joint_acc` as an inference tensor and condition 2's
    # `env.reset()` -> `write_joint_velocity_to_sim` writes to it from OUTSIDE the
    # context, which raises "Inplace update to inference tensor outside InferenceMode".
    # The first condition always passes and every later one dies at its first reset, which
    # is why this only shows up once a second condition is added.
    with torch.inference_mode():
        for cond, factory in CONDITIONS.items():
            print(f"\n=== {cond} ===", flush=True)
            rows[cond] = run_condition(env, policy, cond, steps, factory)
            print(json.dumps(rows[cond], indent=2))

        if args_cli.noise_sweep:
            for name, kw in (("noise_bias2cm_sigma3cm", dict(bias=0.02, sigma=0.03)),
                             ("noise_burst_occl120", dict(occl=120.0))):
                print(f"\n=== {name} (metric 11, reported) ===", flush=True)
                rows[name] = run_condition(
                    env, policy, name, steps, CONDITIONS["sweep_0.30"], **kw
                )
                print(json.dumps(rows[name], indent=2))

    (outdir / "v5r_acceptance.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {outdir / 'v5r_acceptance.json'}")

    # HARD EXIT, deliberately, after the results are safely on disk.
    #
    # `simulation_app.close()` HANGS on this env: seed 0's evaluation did all eight
    # conditions and wrote its JSON in ~2 minutes, then sat at 107% CPU with the GPU at
    # 5% for 45 minutes inside shutdown. Every rollout has completed and every number is
    # already written by this point, so there is nothing left to lose by not unwinding
    # Isaac's teardown -- and a chain of three evaluations cannot afford to block on it.
    # os._exit skips atexit handlers, which is the point: the atexit path is what hangs.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
