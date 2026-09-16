"""AP-1 B -- THE TASK-SPACE PRIMITIVE, all six joints. Operational-space control: analytic
pointing + a tangential camera velocity + a CLOSED-LOOP range constraint + a CBF on the joint
limits, replacing v5-S for the duration of the RECOVER. One axis: A. One configuration axis:
J6 FREE vs J6 LOCKED at v5-S's value.

WHY TASK SPACE. STEP46's joint-space composition (`q_res += J+ v_tan`, added to v5-S's action) was
orthogonal in COMMAND and 27 % radial in EXECUTION, and it degraded `tight<15` at A = 0.10, because
v5-S kept pointing while the residual moved the camera underneath it. Here the pointing is part of
the same solve, and the range is a feedback term rather than a construction:

    f       = p_target - p_cam (root frame),  R = |f|,  fh = f/R
    right   = normalise(fh x z_world),  up = right x fh
    v_tan   = A * V_MAX * (cos(w t) right + sin(w t) up)                w = 0.3 rad/s
    v_rng   = k_r (R - R0) fh                                           CLOSED-LOOP range hold
    w_des   = clip(k_p * theta * ahat, w_max),  ahat = normalise(z_cam x fh)   analytic pointing
    qdot    = argmin ||Jv qdot - (v_tan + v_rng)||^2 + rho^2 ||Jw qdot - w_des||^2 + lam^2 ||qdot||^2
    CBF     = qdot clamped per joint to [-min(qdot_max, k_lim (q - lo)), +min(qdot_max, k_lim (hi - q))]
    q_cmd  += qdot dt,  a = (q_cmd - c)/s

`rho` = 0.30 m is the lever that puts an angular task error in metres at the working range; it is a
weight, not a tuned gain, and it is reported. The CBF is a first-order control-barrier clamp on the
box: it can only ever shrink |qdot|, so the command provably stays in the box, which is
cross-check (d1). Limits are v5-S's REALISED envelope (measured over 3 seeds x 128 envs x 960
post-settle steps of the A = 0 rollouts) INTERSECTED with the 0.9 command envelope -- v5-S's plant
overshoots its own command on j3/j4/j5, so the realised box is not commandable on its own. J6's
limits are the URDF's (+-2.0944 rad) intersected with the same command envelope (+-1.885), because
v5-S never exercised J6: it uses 0.31 rad of 4.19.

MODES
  --mode sweep    : SETTLE under v5-S, then the OSC for the rest of the rollout. A is the axis.
  --mode handoff  : SETTLE under v5-S, OSC RECOVER for --recover-steps, then a null-space return of
                    J6 to v5-S's value (pointing held), then v5-S again -- the three-phase hand-off.
  --mode xcheck   : the paired orthogonality check (b) and the range-constraint check (d2).
"""
from __future__ import annotations

import argparse, ast, json, math, os, sys, time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--steps", type=int, default=1050)
parser.add_argument("--outdir", required=True)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
parser.add_argument("--mode", choices=["sweep", "handoff", "xcheck", "latch", "ap2"], default="sweep")
parser.add_argument("--controller", choices=["osc", "v5s"], default="osc",
                    help="latch mode: who holds the arm while the latch runs. THE ONLY AXIS of B4 -- the "
                         "student, its checkpoint and the gate are identical in both rows.")
parser.add_argument("--student-spec", default="student-gate-base-rd1d",
                    help="AdapterSpec name for --mode latch (retrained + D1d by default, AP-1c)")
parser.add_argument("--latch-converge-steps", type=int, default=150,
                    help="steps of v5-S before the controller takes over, so the latch starts from a CONVERGED state")
parser.add_argument("--latch-window", type=int, default=200, help="steps the latch is given after take-over")
parser.add_argument("--amplitude", type=float, required=True)
parser.add_argument("--j6", choices=["free", "locked"], required=True)
parser.add_argument("--omega", type=float, default=0.3)
parser.add_argument("--kp", type=float, default=3.0, help="pointing gain 1/s")
parser.add_argument("--kr", type=float, default=2.0, help="range-hold gain 1/s (used only when --range-barrier is 0)")
parser.add_argument("--range-barrier", type=float, default=0.05,
                    help="AP-1c: hold the range with a CBF BARRIER |r - r0| <= FRAC*r0 instead of a proportional "
                         "gain. 0 restores STEP47's gain. The barrier is a hard inequality on the radial joint "
                         "velocity, so the range cannot drift past the bound rather than being pulled back to it.")
parser.add_argument("--barrier-alpha", type=float, default=4.0, help="class-K gain of the range barrier, 1/s")
# ---- STEP52 §1: the third action dimension, a range SETPOINT inside the band (not an outward velocity).
parser.add_argument("--range-setpoint", type=float, default=0.0, metavar="K_R",
                    help="gain (1/s) of the setpoint pull v_rng = K_R (R - r*) fh, i.e. a commanded RANGE rate "
                         "K_R (r* - R). 0 (default) = today's law, bit-identical. > 0 also widens the barrier "
                         "guard to [-range-barrier, +range-band-hi] r0, because a setpoint above r0 must be "
                         "reachable inside its own guard; inward stays bounded at -range-barrier.")
parser.add_argument("--range-band-hi", type=float, default=0.10,
                    help="upper guard fraction with --range-setpoint > 0 (the lower one is --range-barrier)")
parser.add_argument("--a3", type=float, default=-1.0 / 3.0,
                    help="the third action, constant over envs and steps in this harness (no policy exists yet). "
                         "r* = r0 (1 - f_lo + (f_lo + f_hi)/2 (a3 + 1)): a3 = -1/3 holds r0, a3 = +1 asks +10 %.")
parser.add_argument("--rho", type=float, default=0.30, help="angular-to-linear task weight, m")
parser.add_argument("--lam", type=float, default=0.02)
parser.add_argument("--wmax", type=float, default=1.5, help="pointing angular rate cap, rad/s")
parser.add_argument("--klim", type=float, default=4.0, help="CBF class-K gain, 1/s")
parser.add_argument("--leaf-k", type=int, default=3, help="AP-1c: K = 3 is the working difficulty (K = 6 was STEP46/47)")
parser.add_argument("--leaf-place", choices=["spec", "ray"], default="spec",
                    help="where the leaves go. spec = the frozen AP-0 draw (default, the byte-identical path). "
                         "ray = disc 0 is planted on the RESET camera's ray by v5s_student_adapter.plan_leaf_on_ray "
                         "so the target starts PARTIAL by construction (discs 1..K-1 unchanged), then frozen in the "
                         "world like every other leaf -- it is a DEMONSTRATION placement and the offline "
                         "reconstructions (ap3_map.py, aggregate_ap31_cue.py) will NOT reproduce such a cell.")
parser.add_argument("--ray-band", choices=["train", "stress", "legacy"], default=None,
                    help="STAGE-0 item 1: the NAMED visible-fraction band the ray placement accepts into, "
                         "HALF-OPEN [lo, hi). train = [0.20, 0.90) (the Stage-0 training distribution); "
                         "stress = [0.10, 0.20) (evaluation only, kept not discarded); legacy = [0.10, 0.90) "
                         "(the label's PARTIAL band, only to reproduce STEP62). REQUIRED with --leaf-place ray: "
                         "the training path must not silently inherit legacy. The two named distributions are "
                         "never pooled.")
parser.add_argument("--supersample", type=int, default=4)
parser.add_argument("--reset-mode", choices=["v5s_handoff", "direct"], default="v5s_handoff",
                    help="STAGE-0 item 1. v5s_handoff = today: reset to the regime's home pose, 90 steps of v5-S, then the "
                         "driver (evaluation route). direct = the episode STARTS in RECOVER: the left pose is drawn from the "
                         "ground-clear pool at reset, the leaf is planted on THAT camera's ray, the relaxed validity rules "
                         "(item 4) re-reset only the rejected envs, and the driver owns step 0. Requires --leaf-place ray.")
parser.add_argument("--reset-max-tries", type=int, default=20, help="direct: per-env re-reset budget before the env is kept and FLAGGED invalid (never dropped)")
parser.add_argument("--start-clearance-m", type=float, default=0.08, help="direct validity: min inter-arm link-origin distance at the start")
parser.add_argument("--start-range-m", type=float, nargs=2, default=(0.15, 0.80), metavar=("LO", "HI"), help="direct validity: camera-target range the executor can hold")
parser.add_argument("--start-exec-bar", type=float, default=0.5, help="direct: a tangent direction counts as EXECUTABLE when executed/commanded > this (recorded as a fraction of 16)")
parser.add_argument("--start-strata", nargs=3, type=float, default=None, metavar=("F_LO", "F_MID", "F_HI"),
                    help="STAGE-0b item B: the TARGET start-state mixture by executable-direction fraction -- "
                         "(share with exec_frac < 0.7, share in [0.7, 0.9), share >= 0.9). The operator's pinned "
                         "pool is 0.15 0.15 0.70. Each env is assigned a stratum by index (exact quotas), draws "
                         "from the matching pool (plain / 2-joint / 3-joint wall-adjacent), and is re-reset until "
                         "its ACHIEVED exec_frac lands in its stratum. Default None = STEP64's unstratified draw, "
                         "which measured 0 of 156 in-cone poses below exec_frac 0.7 (minimum 0.81).")
parser.add_argument("--right-anchor-q", type=float, nargs=6, default=None, metavar="RAD")
parser.add_argument("--right-anchor-cmd", nargs="+", default=None, metavar="RAD|auto",
                    help="STAGE-0 item 2: the joint command the right arm HOLDS while teleported to --right-anchor-q. "
                         "Six floats = the gravity-compensated vector, pinned; 'auto' = calibrate it in-process (settle "
                         "150 steps under the plain anchor, command 2*anchor - q_settled, then reset again) and PRINT it so "
                         "it can be pinned. NOTE auto costs one extra reset: the episode's leaves are then per-env draw 3, "
                         "not draw 2 (ap3_map.N_RESET_DRAWS), so an auto cell is not draw-comparable to a pinned one. "
                         "Default None = command the anchor itself (STEP35; the arm sags 0.094 rad, HANDOFF_STEP63 s9).")
parser.add_argument("--env-spacing", type=float, default=None)
parser.add_argument("--recover-steps", type=int, default=200)
parser.add_argument("--return-steps", type=int, default=120)
parser.add_argument("--post-steps", type=int, default=150)
parser.add_argument("--handoff-seed", type=int, default=7, help="draws the random RECOVER start step")
parser.add_argument("--xcheck-residual", choices=["on", "off"], default="on")
parser.add_argument("--realised-env", default="")
parser.add_argument("--wall-aware", action="store_true",
                    help="AP-1c close, task 3: the EXECUTOR projects out of the commanded tangential velocity any "
                         "component that drives a joint INTO its 0.9 bound (margin < --wall-margin). The executed "
                         "velocity, and its magnitude/direction difference from the commanded one, are logged: that "
                         "map is the feasibility structure a policy would live in.")
parser.add_argument("--wall-margin", type=float, default=0.05, help="joint margin (rad) below which a bound is a wall")
parser.add_argument("--barrier-diag", action="store_true",
                    help="AP-1c close, task 1: log the range barrier's correction BEFORE and AFTER the joint-rate "
                         "active set clamps, per step per joint, into barrier_diag.npz. Diagnostic only: the control "
                         "law is UNCHANGED (the logged quantities are the ones the controller already computes).")
# ---- AP-2 (STEP51): scripted DRIVERS on the (o) executor. The driver emits a unit direction on the
# tangent plane per env per step; the executor (wall-aware OSC) executes what is feasible. The driver
# stops an env on the TRUE exit (analytic vf >= --exit-vf, one step latent) and the OSC holds it at A=0;
# the deployment CLEAR detector (the student's claim run-length, (n)'s candidate) is SCORED on the same
# trajectory as "false exits", it does not steer. HIDDEN-start envs are excluded from the table.
parser.add_argument("--driver", choices=["circle", "spiral", "cue", "cue_neg", "memory", "oracle", "planner", "random", "policy"], default="circle",
                    help="ap2: D1 circle (the orbit), D2 spiral (orbit whose radius grows), D3 cue-follower (keep "
                         "heading while the privileged vf rose over the last --cue-interval steps, else turn +90 deg), "
                         "D3- sign control (the same rule with the condition negated), D4 memory ascent (least-squares "
                         "gradient of vf over the last --mem-window executed displacements), D5 greedy oracle (the "
                         "label's own vf evaluated at 16 directions x {2, 5} cm ahead, every --oracle-every steps), "
                         "PLANNER (STEP52 (f)): the same probe read as a GRADIENT, each direction weighted by its "
                         "executable fraction under the (o) G-row rule, re-planned every --oracle-every steps. It is "
                         "the executor-aware ceiling and the BC teacher, and it replaces D5 in that role.")
parser.add_argument("--ap2-steps", type=int, default=150, help="ap2: driving budget after take-over (steps)")
parser.add_argument("--ap2-horizon", type=int, default=150,
                    help="ap2: the pinned success horizon (steps); the drive may continue past it (--ap2-steps) so the "
                         "later exits are reported as information, the table is scored at the horizon")
parser.add_argument("--ap2-post", type=int, default=60, help="ap2: hold window after the drive budget, for the latch")
parser.add_argument("--best-return", choices=["off", "best", "inplace"], default="off",
                    help="D2 (D2_PREREG_2026-09-16): after the drive budget, TIMEOUT envs return to a stored pose and re-verify with fresh "
                         "perception. off = today's harness (byte-identical path). best = the most recent of the top-3 c_hat CLAIM frames "
                         "(fallback: top-3 over all frames, flagged). inplace = the pose at the last drive decision (the control arm). "
                         "Schedule replaces --ap2-post: return 90 -> settle 30 -> verify 60 decisions; the hold counter resets at verify start.")
parser.add_argument("--d2-return-steps", type=int, default=90); parser.add_argument("--d2-settle-steps", type=int, default=30)
parser.add_argument("--d2-verify-steps", type=int, default=60)
parser.add_argument("--d2-reach", default="", metavar="V5R_CKPT",
                    help="D2-2 (D2_2_REACH_PREREG_2026-09-16): install v5-R's right-arm action term + reacher observation + LatchedEstimator "
                         "(all verbatim from v5s_phase1b.py); the right arm holds REST (joint 5 clipped at 0.70 by the term) until the D2 "
                         "acceptance (search stop / verify fire) writes the adapter's latch fields, then v5-R reaches for --d2-reach-steps "
                         "decisions appended after the D2 schedule. Empty = off (byte-identical path).")
parser.add_argument("--d2-reach-steps", type=int, default=300)
parser.add_argument("--record-third", action="store_true",
                    help="headless video: add a third-person TiledCamera per env (phasec_scene_gallery's 'third' view) and dump its RGB "
                         "beside every wrist frame dump (frames/third_env###_k####.png). Nothing in the loop reads it; off by default.")
parser.add_argument("--d2-verify-vf-hat-lo", type=float, default=-1.0,
                    help="D2: the vf_hat LOWER bound used by the hold counter for RETURNING envs (return/settle/verify windows). -1 = the "
                         "search's --stop-vf-hat (no-op). 0.0 = usable_view_v2 (AP_EPISODE_CONTRACT_usable_view_v2.json): claim AND "
                         "vf_hat <= max, no visibility lower bound. The search phase is untouched (returning is False before decision 300).")
parser.add_argument("--d2-ramp-rad", type=float, default=0.0,
                    help="D2 amendment 3: if > 0, the return command RAMPS from the pose at the last drive decision toward q_best by at most "
                         "this many rad per joint per decision (a step target saturates the wrist actuator on large moves; the arm falls to "
                         "its physical stop). 0 = the amendment-2 step command.")
parser.add_argument("--exit-vf", type=float, default=0.90, help="ap2: the TRUE exit = analytic vf >= this (CLEAR)")
parser.add_argument("--exit-claims", type=int, default=3, help="ap2: the deployment detector = this many consecutive claims")
# ---- STEP52 (b): the STOP is the one axis. What halts the drive and starts the latch clock.
parser.add_argument("--stop-rule", choices=["true_vf", "vf_hat", "claim"], default="true_vf",
                    help="true_vf = the privileged analytic vf >= --exit-vf (STEP51's, the default and the "
                         "bit-identical path); vf_hat = the DEPLOYMENT signal n_red / n_fp(r_hat) >= --stop-vf-hat "
                         "held --stop-hold steps (needs a --student-spec with vf_hat_diag); claim = --exit-claims "
                         "consecutive claims, the (n) candidate. The TRUE exit is recorded on every row either way.")
parser.add_argument("--stop-vf-hat", type=float, default=0.90)
parser.add_argument("--stop-hold", type=int, default=10)
parser.add_argument("--post-stop-hold", choices=["task", "joint"], default="task",
                    help="AP-3.1 item 3: what holds the arm after the STOP. task = today: the OSC keeps running its pointing task at\n"
                         "A = 0 (measured on STEP53 env 90: 109 mm of camera travel and 2.0 rad of joint wind-up over a 345-step hold\n"
                         "with EVERY task velocity zero -- the pointing term re-aims through a CBF-clamped null space). joint = the\n"
                         "joint configuration at the stop is FROZEN and commanded as-is; the OSC still runs for its logs. NOTE the OSC\n"
                         "points at the PRIVILEGED target on every step (:763), never at the live claim, so a latched-point hold would\n"
                         "change nothing about the aim; this is the hold that addresses the env-90 intent.")
parser.add_argument("--reenter-vf-hat", type=float, default=0.0,
                    help="AP-3.1 item 3: re-enter RECOVER from the hold iff vf_hat < this, held --reenter-hold steps, no claim window\n"
                         "in progress (claim_run == 0), and drive budget left. 0 = never (today's behaviour).")
parser.add_argument("--reenter-hold", type=int, default=10)
parser.add_argument("--stop-gate", choices=["live", "claim"], default="live",
                    help="AP-3.2 (c): which frames the vf_hat stop run counts. live = today: every LIVE frame (c_hat >= 0.10).\n"
                         "claim = only CLAIM frames (c_hat >= 0.90 AND border AND FK-clear -- the (p) gate, applied to the stop\n"
                         "itself). Counterfactual on STEP53's logs: false stops 0.181 -> 0.056, recall after true exit 0.976 -> 0.929.")
parser.add_argument("--stop-vf-hat-max", type=float, default=float("inf"),
                    help="AP-3.3: the stop hold-counter additionally requires vf_hat <= this. Default inf = no-op (STEP56 unchanged). "
                         "1.036 = one quantum above 1.0: excludes physically impossible readings (env 90: vf_hat 4.98 on a claim "
                         "frame) that the joint hold can freeze into a latchable false stop (STEP56 6.1).")
# ---- Phase A (AP_PHASE_A_DESIGN_2026-09-12.md). Every default reproduces the pre-Phase-A path exactly.
parser.add_argument("--target-source", choices=["true", "student"], default="true",
                    help="A4: where the executor's DIRECTION comes from. true = the privileged target lifted through FK (legacy, "
                         ":1009-1011). student = the adapter's fed bearing b_out (LIVE keypoint | BRIDGE re-projection | PRIOR box "
                         "centre), rotated into the root/world frames; the RANGE stays privileged (barrier R/R0). ap2 mode only.")
parser.add_argument("--log-frame", action="store_true",
                    help="A4: log per step the 3-D commanded tangential direction under BOTH bases (true and student) and the "
                         "adapter src, to frame.npz, so the direction-difference bars are measured, not reconstructed.")
parser.add_argument("--policy-ckpt", default="",
                    help="Phase C: --driver policy reads RL_AP_OBS_SPEC_V1 (frame stack 4) at every decision through the SAME assembler as "
                         "--log-obs-v1 (forced on) and emits the actor mean as the 2-D tangent command (unit direction, dead zone 0.05). "
                         "Path to model_<I>.pt; runner_cfg.json is read from its directory.")
parser.add_argument("--log-obs-v1", action="store_true",
                    help="A1: assemble RL_AP_OBS_SPEC_V1 online at every decision (o_0 included) and save obs_v1.npz; "
                         "the stop_run counter is cross-checked against the (p) hold counter.")
parser.add_argument("--w-radial", type=float, default=1.0,
                    help="AP-3.1 item 4: weight of the RADIAL row of the linear task, fh.(Jv qdot) vs fh.v_rng. The brief's\n"
                         "'range task weight' does not exist -- v_des = v_tan + v_rng enters as ONE 3-row block (:272, :285) --\n"
                         "so the block is split along fh: w_r^2 ||fh.(Jv qd) - fh.v||^2 + w_t^2 ||P_perp (Jv qd - v)||^2. At\n"
                         "(w_r, w_t) = (1, 1) the ORIGINAL two lines run unchanged (offline: max |dqd| 2.6e-13 on 256 states).")
parser.add_argument("--w-tangential", type=float, default=1.0)
parser.add_argument("--cue-interval", type=int, default=10)
parser.add_argument("--mem-window", type=int, default=30)
parser.add_argument("--mem-floor", type=float, default=1.0, help="ap2 memory: |grad vf| (1/m) below which the heading is kept")
parser.add_argument("--oracle-every", type=int, default=5)
parser.add_argument("--spiral-tau", type=float, default=2.5, help="ap2 spiral: omega(t) = omega/(1 + t/tau), radius grows linearly")
parser.add_argument("--dump-envs", default="", help="ap2 (STEP52 item a): 'partial' = every PARTIAL-start env, or a comma list of env ids; "
                                                     "saves annotated wrist frames every --dump-every control steps and a 12-frame contact sheet per env")
parser.add_argument("--dump-every", type=int, default=10)
parser.add_argument("--viewer", action="store_true",
                    help="ap2 LIVE: the Isaac viewer on $DISPLAY (camera parked on --viewer-env at take-over) + a wrist-camera "
                         "window with the same annotations as the contact sheets, paced to real time x --viewer-slow; ESC in "
                         "the wrist window stops. Use a small --num-envs (8). Nothing in the executor changes.")
parser.add_argument("--viewer-env", default="partial", help="'partial' = the first PARTIAL-start env at take-over, or an env id")
parser.add_argument("--viewer-slow", type=float, default=2.0, help="real-time slow-down factor for the live run")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
RIGHT_CMD, RIGHT_CMD_AUTO = None, False
if args_cli.right_anchor_cmd is not None:
    if args_cli.right_anchor_q is None:
        parser.error("--right-anchor-cmd needs --right-anchor-q (the pose it holds)")
    if len(args_cli.right_anchor_cmd) == 1 and args_cli.right_anchor_cmd[0] == "auto":
        RIGHT_CMD_AUTO = True
    elif len(args_cli.right_anchor_cmd) == 6:
        RIGHT_CMD = [float(x) for x in args_cli.right_anchor_cmd]
    else:
        parser.error("--right-anchor-cmd takes six floats or the single token auto")
if args_cli.leaf_place == "ray" and args_cli.ray_band is None:
    parser.error("--leaf-place ray requires --ray-band {train,stress,legacy} (STAGE-0 item 1)")
if args_cli.leaf_place != "ray" and args_cli.ray_band is not None:
    parser.error("--ray-band applies only to --leaf-place ray")
if args_cli.reset_mode == "direct" and args_cli.leaf_place != "ray":
    parser.error("--reset-mode direct requires --leaf-place ray (a spec K=1 draw almost never occludes; STEP63)")
if args_cli.reset_mode == "direct" and args_cli.mode != "ap2":
    parser.error("--reset-mode direct is an ap2 (driver) mode")
if args_cli.driver == "policy":
    if not args_cli.policy_ckpt:
        parser.error("--driver policy needs --policy-ckpt")
    args_cli.log_obs_v1 = True
args_cli.headless = not args_cli.viewer
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import DualPiperV5SPPORunnerCfg  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import (  # noqa: E402
    POINTING_CONE_HALF_FOV_DEG as HALF_FOV_DEG, _optical_frame_world_pose)
from isaac_so_arm101.perception import occluders, synthetic  # noqa: E402
import ap1_common as C  # noqa: E402
import v5s_student_adapter as sa  # noqa: E402
import ap3_map  # noqa: E402  (sphere_probe for nearest-CLEAR on the episode's actual leaves)
RAY_BAND = None if args_cli.ray_band is None else sa.RAY_BANDS[args_cli.ray_band]
_BANDSTR = "" if RAY_BAND is None else f" band {args_cli.ray_band} [{RAY_BAND[0]:.2f}, {RAY_BAND[1]:.2f})"

SMOKE = ROOT / "scripts" / "analysis" / "v5s_smoke.py"


def _settle_steps():
    for node in ast.walk(ast.parse(SMOKE.read_text(), filename=str(SMOKE))):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SETTLE_STEPS":
                    return int(ast.literal_eval(node.value))
    raise RuntimeError("SETTLE_STEPS not found")


SETTLE_STEPS = _settle_steps()
COS_FOV = math.cos(math.radians(HALF_FOV_DEG))
#: the probe grid D5 and the (f) planner share: 16 tangent directions on a 2 cm and a 5 cm ring
NDIR, RADII = 16, (0.02, 0.05)
QDOT_MAX = 0.15
import ap_osc as _ap_osc  # noqa: E402
assert _ap_osc.QDOT_MAX == QDOT_MAX, (_ap_osc.QDOT_MAX, QDOT_MAX)
J6_V5S = -0.19                                  # v5-S's realised j6 median, STEP46 A=0 rollouts
CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT,
           command_name="right_ee_pose")
LEFT_LINKS = ("left_link3", "left_link4", "left_link5", "left_link6")
RIGHT_LINKS = ("right_link3", "right_link4", "right_link5", "right_link6")


from ap_osc import OSC  # noqa: E402  (Phase C: the executor class lives in ap_osc.py; P = args_cli below)

# ---------------------------------------------------------------------------- AP-2 drivers (STEP51)
class Driver:
    """Emits a unit direction per env in the WORLD tangent basis (rt, up) the loop passes in. Every
    driver sees only what its row is defined on: D1/D2 nothing, D3/D3-/D4 the privileged analytic vf
    (the reward signal AP-3 would be trained on) and the executed camera displacement, D5 the leaf
    geometry through the label's own vf evaluator at probe poses. None sees the executor's walls."""

    def __init__(self, kind, N, dev, dt, v_nom, seed=None, T=None):
        self.kind = kind; self.N = N; self.dev = dev; self.dt = dt; self.v_nom = v_nom
        self.phi_tab = None
        if kind == "random":   # A5: per-env SeedSequence([seed, 5151, env]) headings, one stream per scene, resampled EVERY step
            assert seed is not None and T is not None, "random driver needs seed and T"
            self.phi_tab = torch.from_numpy(C.random_heading_table(seed, N, T)).to(dev)
        self.phi = torch.zeros(N, dtype=torch.float64, device=dev)
        self.obs_row = None; self.stack = None; self.actor = None
        if kind == "policy":   # Phase C: the trained actor on RL_AP_OBS_SPEC_V1 x FRAME_STACK
            import rl_ap_obs_spec_v1 as _S
            from rsl_rl.modules import ActorCritic
            from tensordict import TensorDict
            ck = Path(args_cli.policy_ckpt); rc = json.loads((ck.parent / "runner_cfg.json").read_text())
            pc = {k_: v_ for k_, v_ in rc["policy"].items() if k_ != "class_name"}
            dummy = TensorDict({"policy": torch.zeros(1, _S.OBS_DIM * _S.FRAME_STACK), "critic": torch.zeros(1, 6)}, batch_size=[1])
            self.actor = ActorCritic(dummy, rc["obs_groups"], 2, **pc).to(dev)
            sd = torch.load(str(ck), map_location=dev, weights_only=False)["model_state_dict"]
            self.actor.load_state_dict(sd); self.actor.eval()
            self._TD = TensorDict; self._S = _S
            from ap_rl_action import direction_from_action as _dfa
            self._dir_from_action = _dfa
            print(f"[driver] policy: {ck} loaded ({sum(p_.numel() for p_ in self.actor.parameters())} params); obs {_S.OBS_DIM}x{_S.FRAME_STACK}", flush=True)
        self.vf_ref = None
        self.hist_dop, self.hist_dvf, self.hist_len = [], [], []
        self.dir_w = None
        self.n_turn = torch.zeros(N, dtype=torch.float64, device=dev)
        self.n_replan = 0

    def command(self, k, vf_prev, dop_prev, dvf_prev, rt, up, probe, exec_w=None):
        """k = control step (0-based). vf_prev (N,) = vf of the last rendered state; dop_prev (N,3) = the
        camera's executed world displacement over the last step; dvf_prev (N,) = its vf change."""
        w0, tau, N, dev = args_cli.omega, args_cli.spiral_tau, self.N, self.dev
        pi2 = math.pi / 2
        if self.kind == "circle":
            self.phi = torch.full((N,), w0 * k * self.dt, dtype=torch.float64, device=dev)
        elif self.kind == "spiral":
            s = k * self.dt
            self.phi = torch.full((N,), w0 * tau * math.log1p(s / tau), dtype=torch.float64, device=dev)
        elif self.kind == "random":
            self.phi = self.phi_tab[k]                       # A5: uniform angle, magnitude is the executor's A * V_MAX (:320)
        elif self.kind == "policy":
            assert self.obs_row is not None, "the loop must set drv.obs_row = OBSV1_X[-1] before command()"
            row = torch.as_tensor(self.obs_row, dtype=torch.float32, device=dev)
            if k == 0 or self.stack is None:
                self.stack = row[:, None, :].expand(-1, self._S.FRAME_STACK, -1).clone()     # the frame stack is filled with o_0 (PHASE_B §2.1)
            else:
                self.stack = torch.roll(self.stack, -1, dims=1); self.stack[:, -1] = row
            with torch.inference_mode():
                a2 = self.actor.act_inference(self._TD({"policy": self.stack.reshape(N, -1)}, batch_size=[N])).double()
            # the shared, finite-checked mapping of ap_rl_env (PHASE_B §8: normalise-raw, dead zone keeps the previous heading)
            d2 = self._dir_from_action(a2, torch.stack([torch.cos(self.phi), torch.sin(self.phi)], -1))
            self.phi = torch.atan2(d2[:, 1], d2[:, 0])
        else:
            if k > 0:
                self.hist_dop.append(dop_prev); self.hist_dvf.append(dvf_prev); self.hist_len.append(dop_prev.norm(dim=-1))
            if self.kind in ("cue", "cue_neg"):
                if k == 0 or self.vf_ref is None:
                    self.vf_ref = vf_prev.clone()
                elif k % args_cli.cue_interval == 0:
                    rose = (vf_prev - self.vf_ref) > 0.0
                    keep = rose if self.kind == "cue" else ~rose
                    self.phi = torch.where(keep, self.phi, self.phi + pi2); self.n_turn += (~keep).double()
                    self.vf_ref = vf_prev.clone()
            elif self.kind == "memory":
                W = args_cli.mem_window
                if len(self.hist_dop) >= 10:
                    D = torch.stack(self.hist_dop[-W:], 1); Y = torch.stack(self.hist_dvf[-W:], 1)        # (N,W,3), (N,W)
                    X = torch.stack([(D * rt[:, None]).sum(-1), (D * up[:, None]).sum(-1)], -1)            # (N,W,2)
                    G = X.transpose(1, 2) @ X + 1e-8 * torch.eye(2, dtype=torch.float64, device=dev)
                    g = torch.linalg.solve(G, torch.einsum("nwi,nw->ni", X, Y))                            # dvf per metre
                    ok = g.norm(dim=-1) > args_cli.mem_floor
                    self.phi = torch.where(ok, torch.atan2(g[:, 1], g[:, 0]), self.phi)
            elif self.kind == "planner":
                # STEP52 (f): the same 16 x {2, 5} cm probe as D5, read as a FINITE-DIFFERENCE GRADIENT
                # rather than an argmax, with each direction weighted by what the executor can actually
                # execute along it (the G-row rule at the current q, passed in as `exec_w`). D5's failure
                # mode was commanding into walls it cannot see (13 % blocked steps, STEP51 §2.2); this is
                # the same information plus the feasibility the policy will observe.
                if k % args_cli.oracle_every == 0:
                    vfp = probe(rt, up, vf_prev)[2]                                   # (N, R*NDIR)
                    R_ = vfp.shape[1] // NDIR
                    V = vfp.reshape(N, R_, NDIR).double() - vf_prev[:, None, None]
                    rad = torch.tensor(RADII[:R_], dtype=torch.float64, device=dev)[None, :, None]
                    th = torch.arange(NDIR, dtype=torch.float64, device=dev) * (2 * math.pi / NDIR)
                    w = (exec_w if exec_w is not None else torch.ones(N, NDIR, dtype=torch.float64, device=dev))
                    gx = ((V / rad) * w[:, None, :] * torch.cos(th)[None, None, :]).sum((1, 2))
                    gy = ((V / rad) * w[:, None, :] * torch.sin(th)[None, None, :]).sum((1, 2))
                    self.n_replan += 1
                    ok = torch.hypot(gx, gy) > args_cli.mem_floor
                    self.phi = torch.where(ok, torch.atan2(gy, gx), self.phi)
            elif self.kind == "oracle":
                if k % args_cli.oracle_every == 0:
                    best, improve = probe(rt, up, vf_prev)[:2]; self.n_replan += 1
                    self.dir_w = best if self.dir_w is None else torch.where(improve[:, None], best, self.dir_w)
                self.phi = torch.atan2((self.dir_w * up).sum(-1), (self.dir_w * rt).sum(-1))
            # STUCK RULE (D3/D3-/D4 only): an executor that blocks the heading gives the cue nothing to
            # read, so a heading that produced < 20 % of the nominal travel over 10 steps is turned.
            if self.kind in ("cue", "cue_neg", "memory") and k >= 10 and k % 10 == 0:
                trav = torch.stack(self.hist_len[-10:], 0).sum(0)
                stuck = trav < 0.2 * 10 * self.v_nom * self.dt
                self.phi = torch.where(stuck, self.phi + pi2, self.phi); self.n_turn += stuck.double()
        return torch.stack([torch.cos(self.phi), torch.sin(self.phi)], -1)


def main() -> int:
    t0 = time.perf_counter()
    out = Path(args_cli.outdir); out.mkdir(parents=True, exist_ok=True)
    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.env_spacing is not None:
        cfg.scene.env_spacing = args_cli.env_spacing
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    if args_cli.viewer:
        cfg.viewer.eye = (1.15, -1.0, 0.85); cfg.viewer.lookat = (0.22, -0.18, 0.28)      # v5s_phase1b --live's framing, env 0
    cfg.actions.right_arm_action.seed = args_cli.seed
    import v5s_regime
    print(f"[regime] {v5s_regime.install(cfg, regime='R-deploy', start_pose='home', right_anchor_q=args_cli.right_anchor_q, right_anchor_cmd=RIGHT_CMD)}")
    if args_cli.mode in ("latch", "ap2"):
        aspec = sa.SPECS[args_cli.student_spec]
        if args_cli.log_obs_v1 and not aspec.vf_hat_diag:
            raise SystemExit("ABORT: --log-obs-v1 needs a --student-spec with vf_hat_diag (o_k carries vf_hat / stop_hot)")
        sa.install(cfg, aspec, CAM)
        print(f"[student] spec {aspec.name}  ckpt {Path(aspec.student_ckpt).parent.name}  mask_aware {aspec.mask_aware}  "
              f"latch {aspec.latch_n} claims, {aspec.latch_mode}-frame < {aspec.latch_dr_mm} mm, "
              f"border {aspec.claim_border_px} px, fk mask {aspec.claim_fk_mask}")
    sa.add_render_scene(cfg, env_spacing=args_cli.env_spacing, occluder="leaf", leaf_k=args_cli.leaf_k,
                        leaf_place=args_cli.leaf_place, leaf_band=RAY_BAND,
                        start_pose="pool" if args_cli.reset_mode == "direct" else "cfg",
                        start_range=tuple(args_cli.start_range_m))
    if args_cli.d2_reach:
        from isaaclab.managers import ManagerTermBase, ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, SceneEntityCfg
        from isaaclab.utils import configclass
        from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
        import isaac_so_arm101.tasks.reach.mdp as reach_mdp
        from isaac_so_arm101.training.mdp.dual_piper_j5_clipped_action import J5ClippedNormalisedJointPositionActionCfg
        # D2-2: the RIGHT arm is v5-R's, not exogenous -- its standard (j5-clipped) D1/D2 term, verbatim from v5s_phase1b.py
        cfg.actions.right_arm_action = J5ClippedNormalisedJointPositionActionCfg(
            asset_name="robot", joint_names=["right_joint.*"], integrate_from="command", clip_action=1.0,
            clipped_joint_name="right_joint5", clipped_joint_limit=0.7)

        class LatchedEstimator(ManagerTermBase):
            """v5s_phase1b.LatchedEstimator, verbatim, plus the D2 mask (amendment 1): the estimator goes live only once the D2
            acceptance (search stop / verify fire) has written the adapter's latch fields; the adapter's own latch does not feed v5-R."""
            STALENESS_CAP = 30.0

            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                N, dev = self.num_envs, self.device
                r = env.cfg.commands.right_ee_pose.ranges
                centre_b = torch.tensor([0.5 * (r.pos_x[0] + r.pos_x[1]), 0.5 * (r.pos_y[0] + r.pos_y[1]), 0.5 * (r.pos_z[0] + r.pos_z[1])], device=dev)
                self.box_center_w = env.scene.env_origins + centre_b
                self._acquired = torch.zeros(N, dtype=torch.bool, device=dev)
                self._last_estimate = self.box_center_w.clone()
                self._staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
                self._delayed_estimate = self.box_center_w.clone(); self._delayed_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
                self.output_estimate = self.box_center_w.clone(); self.output_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
                env.dp_target_estimator = self
                env.d2_latch_ok = torch.zeros(N, dtype=torch.bool, device=dev)          # the D2 mask

            def reset(self, env_ids=None):
                idx = slice(None) if env_ids is None else env_ids
                self._acquired[idx] = False; self._last_estimate[idx] = self.box_center_w[idx]
                self._staleness[idx] = self.STALENESS_CAP; self._delayed_estimate[idx] = self.box_center_w[idx]; self._delayed_staleness[idx] = self.STALENESS_CAP
                return {}

            def __call__(self, env):
                ad = env.v5s_student_adapter
                visible = ad.latched.clone() & env.d2_latch_ok
                latched_w = ad.latched_point_root + env.scene.env_origins
                out = self._delayed_estimate.clone(); out_s = self._delayed_staleness.clone()
                self._acquired = self._acquired | visible
                estimate = torch.where(visible[:, None], latched_w, torch.where(self._acquired[:, None], self._last_estimate, self.box_center_w))
                self._staleness = torch.where(visible, torch.zeros_like(self._staleness),
                                              torch.where(self._acquired, self._staleness + 1.0, torch.full_like(self._staleness, self.STALENESS_CAP)))
                self._last_estimate = estimate; self._delayed_estimate = estimate; self._delayed_staleness = self._staleness.clone()
                self.output_estimate = out; self.output_staleness = out_s
                return out

        @configclass
        class EstimateCfg(ObsGroup):
            estimated_target_position = ObsTerm(func=LatchedEstimator)
            def __post_init__(self): self.enable_corruption = False; self.concatenate_terms = True

        @configclass
        class ReacherCfg(ObsGroup):
            right_q_norm = ObsTerm(func=mdp.right_q_norm, noise=Unoise(n_min=-0.01, n_max=0.01), params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])})
            right_qdot_norm = ObsTerm(func=mdp.right_qdot_norm, noise=Unoise(n_min=-0.01, n_max=0.01), params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])})
            right_last_action = ObsTerm(func=reach_mdp.last_action, params={"action_name": "right_arm_action"})
            target_pos_rightbase = ObsTerm(func=mdp.target_pos_rightbase)
            ee_to_target = ObsTerm(func=mdp.ee_to_target_rightbase)
            staleness = ObsTerm(func=mdp.estimate_staleness)
            confidence = ObsTerm(func=mdp.target_confidence)
            # D2-2 amendment 2: NO corruption here. The Unoise terms draw from the GLOBAL torch RNG, which is also the target-sampling
            # stream -- with them on, every scene of a seed changed (gate 6.1 caught it: start poses 3.6 rad apart). v5-R is evaluated on
            # noise-free proprioception (the +-0.01 noise was a zero-mean training-time corruption; in-distribution without it).
            def __post_init__(self): self.enable_corruption = False; self.concatenate_terms = True
        cfg.observations.estimate = EstimateCfg()
        cfg.observations.reacher = ReacherCfg()
        # STEP41's trap: the schedule (300 + 400 + 30 + 60 + 300 = 1090 rows) must fit in ONE episode; the v5S cfg's 36 s = 1080 steps
        # would reset the env (new target, latch cleared) 10 decisions before the reach window ends. Phase 1b's fix, verbatim: 60 s and
        # target resampling pushed past the episode.
        cfg.episode_length_s = 60.0
        cfg.commands.right_ee_pose.resampling_time_range = (61.0, 61.0)
    if args_cli.record_third:
        # phasec_scene_gallery's 'third' view, inlined (that module launches its own Kit app at import time)
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg as _TCC
        _v = dict(eye=(0.80, -0.62, 0.55), lookat=(0.20, -0.12, 0.28), focal=18.0); _TW, _TH = 640, 480
        def _laq(eye, lookat):
            f = np.asarray(lookat, np.float64) - np.asarray(eye, np.float64); f /= np.linalg.norm(f)
            l = np.cross([0.0, 0.0, 1.0], f); l /= np.linalg.norm(l); u = np.cross(f, l); R = np.stack([f, l, u], axis=1); t = np.trace(R)
            if t > 0:
                sq = math.sqrt(t + 1.0) * 2; w = 0.25 * sq; x = (R[2, 1] - R[1, 2]) / sq; y = (R[0, 2] - R[2, 0]) / sq; z = (R[1, 0] - R[0, 1]) / sq
            else:
                i = int(np.argmax(np.diag(R)))
                if i == 0: sq = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / sq; x = 0.25 * sq; y = (R[0, 1] + R[1, 0]) / sq; z = (R[0, 2] + R[2, 0]) / sq
                elif i == 1: sq = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / sq; x = (R[0, 1] + R[1, 0]) / sq; y = 0.25 * sq; z = (R[1, 2] + R[2, 1]) / sq
                else: sq = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / sq; x = (R[0, 2] + R[2, 0]) / sq; y = (R[1, 2] + R[2, 1]) / sq; z = 0.25 * sq
            q = np.array([w, x, y, z]); q /= np.linalg.norm(q); return tuple(float(v) for v in q)
        setattr(cfg.scene, "third_cam", _TCC(prim_path="{ENV_REGEX_NS}/third_cam", update_period=0.0, width=_TW, height=_TH, data_types=["rgb"],
                                             spawn=sim_utils.PinholeCameraCfg(focal_length=_v["focal"], horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
                                             offset=_TCC.OffsetCfg(pos=_v["eye"], rot=_laq(_v["eye"], _v["lookat"]), convention="world")))
    env_w = sa.RenderEnv(cfg=cfg)
    agent_cfg = DualPiperV5SPPORunnerCfg()
    if args_cli.d2_reach:
        # D2-2: the action space is 12-dim (v5-R's right term + v5-S's left term); the rsl_rl runner would size its ActorCritic from the env
        # and refuse the 6-action v5-S checkpoint. Load BOTH policies here, the way v5s_phase1b.py does (policy_loader) -- and HERE, before
        # torch.manual_seed below: building an ActorCritic draws random init weights from the global torch RNG, and that RNG is the
        # target-sampling stream; loading after the seed shifted every scene (gate 6.1 caught it twice). Obs dims from the observation
        # manager, no reset needed.
        import policy_loader as _pl
        import isaac_so_arm101.training.agents.rsl_rl_ppo_cfg as _rc
        _dims = env_w.unwrapped.observation_manager.group_obs_dim
        _v5s = _pl.load_actor(args_cli.checkpoint, int(_dims["policy"][0]), int(_dims["critic"][0]), 6, _rc.DualPiperV5SPPORunnerCfg(), device=args_cli.device)
        _v5r = _pl.load_actor(args_cli.d2_reach, int(_dims["reacher"][0]), 13, 6, _rc.DualPiperV5RJ5ClipPPORunnerCfg(), device=args_cli.device)
        policy = lambda o: _pl.act(_v5s, o["policy"])
        print(f"[d2-reach] v5-S (policy {int(_dims['policy'][0])}, critic {int(_dims['critic'][0])}) and v5-R (reacher {int(_dims['reacher'][0])}) loaded via policy_loader BEFORE the seed")
        wrapped = runner = None
        # RslRlVecEnvWrapper.__init__ calls env.reset() once (vecenv_wrapper.py:67). The render env's per-env numpy streams (pool pose,
        # leaf, target) advance per reset and are NOT re-seeded by torch.manual_seed, so the reset COUNT before the scene draw must match
        # the non-reach path ("the harness resets TWICE before the strata redraw -- match it or scenes differ"). Gate 6.1 caught the miss.
        env_w.reset()
    else:
        wrapped = RslRlVecEnvWrapper(env_w, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=args_cli.device)
    env = env_w.unwrapped
    right = env.action_manager.get_term("right_arm_action")
    left = env.action_manager.get_term("left_arm_action")
    robot = env.scene["robot"]; dev = env.device
    chain = C.LeftChain(dev)
    xa = chain.check(n=200)
    if not xa["pass"]:
        raise SystemExit("ABORT: cross-check (a) failed")
    c_env, s_env = left.envelope
    lo_cmd, hi_cmd = left.soft_limits
    ren = np.load(args_cli.realised_env) if args_cli.realised_env else None
    lo = lo_cmd[0].double().clone(); hi = hi_cmd[0].double().clone()
    if ren is not None:
        lo = torch.maximum(lo, torch.tensor(ren[0], dtype=torch.float64, device=dev))
        hi = torch.minimum(hi, torch.tensor(ren[1], dtype=torch.float64, device=dev))
    lo[5] = max(float(lo_cmd[0, 5]), float(chain.urdf_lo[5]))       # J6: the URDF's, intersected with the command box
    hi[5] = min(float(hi_cmd[0, 5]), float(chain.urdf_hi[5]))
    print("[limits] OSC box (realised env AND command env; J6 = URDF AND command env):")
    for i in range(6):
        print(f"    left_joint{i+1}: [{float(lo[i]):+.4f}, {float(hi[i]):+.4f}]  width {float(hi[i]-lo[i]):.4f}")
    left_dof = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    # STAGE-0 item 2/5: the right arm is meant to be STATIC for the whole AP episode. `right` is the
    # exogenous term (motion already off, anchor fixed); `processed_actions` is the q it COMMANDS.
    right_dof = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
    li = [robot.body_names.index(b) for b in LEFT_LINKS]; ri = [robot.body_names.index(b) for b in RIGHT_LINKS]
    # STAGE-0b item D: the creep investigation needs ALL links, not the link3-6 subset the executor
    # metric uses -- a self-collision between (say) link2 and link7 is invisible to `inter`.
    li_all = [i for i, b in enumerate(robot.body_names) if b.startswith("left_")]
    ri_all = [i for i, b in enumerate(robot.body_names) if b.startswith("right_")]
    dt = float(env.step_dt)
    # V_MAX, pinned exactly as STEP46: median over 2000 envelope configs x random directions
    rng = np.random.default_rng(0)
    qs = c_env[0].double().cpu().numpy() + s_env[0].double().cpu().numpy() * rng.uniform(-1, 1, (2000, 6))
    vv = rng.normal(size=(2000, 3)); vv /= np.linalg.norm(vv, axis=1, keepdims=True)
    _, Jv_s, _ = chain.forward(torch.tensor(qs, dtype=torch.float64, device=dev))
    A_s = Jv_s @ Jv_s.transpose(1, 2) + 0.02 ** 2 * torch.eye(3, dtype=torch.float64, device=dev)
    dq_s = torch.einsum("bji,bj->bi", Jv_s, torch.linalg.solve(A_s, torch.tensor(vv, dtype=torch.float64, device=dev)))
    V_MAX = float(QDOT_MAX / torch.median(dq_s.abs().max(dim=1).values))
    A = float(args_cli.amplitude)
    SS = int(args_cli.supersample)
    CAMSS = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)
    print(f"[osc] mode {args_cli.mode}  A {A}  J6 {args_cli.j6}  V_MAX {V_MAX:.5f} m/s  |v_tan| {A*V_MAX:.5f} m/s  "
          f"kp {args_cli.kp} kr {args_cli.kr} rho {args_cli.rho} lam {args_cli.lam} klim {args_cli.klim} wmax {args_cli.wmax}")
    if args_cli.range_setpoint > 0.0:
        print(f"[range] SETPOINT law K_R {args_cli.range_setpoint} /s, a3 {args_cli.a3:+.4f} -> r* = "
              f"{1.0 - args_cli.range_barrier + 0.5 * (args_cli.range_barrier + args_cli.range_band_hi) * (args_cli.a3 + 1.0):.4f} r0; "
              f"guard [{1.0 - args_cli.range_barrier:.2f}, {1.0 + args_cli.range_band_hi:.2f}] r0 (asymmetric)")
    else:
        print(f"[range] barrier law (today's): |r - r0| <= {args_cli.range_barrier} r0, alpha {args_cli.barrier_alpha}")

    if args_cli.d2_reach:
        torch.manual_seed(args_cli.seed)               # v5-R's term has no exogenous motion to disable / reseed
    else:
        right.set_motion(False); right.reseed(args_cli.seed); torch.manual_seed(args_cli.seed)
    obs, _ = env.reset()
    if args_cli.d2_reach:
        _rids = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
        _REST = torch.tensor(args_cli.right_anchor_q, dtype=torch.float32, device=env.device)[None].expand(env.num_envs, 6).contiguous()
        def _park_right():
            """D2-2: the exogenous term wrote REST as the right arm's joint STATE at reset; v5-R's term does not, and its reset() holds
            'where you are' (the URDF zero). Write REST as state (zero velocity) and re-sync the term's command so the hold starts AT REST."""
            robot.write_joint_state_to_sim(_REST, torch.zeros_like(_REST), joint_ids=_rids)
            right.reset()
        _park_right()
    RIGHT_CAL = None
    if RIGHT_CMD_AUTO:
        # STAGE-0 item 2 calibration: settle under the plain anchor (left arm held at zero action), read the
        # equilibrium, command its first-order gravity compensation, and start the episode over. 150 steps
        # = 5 s > 5 tau; the settle is flat from ~90 (HANDOFF_STEP63 s9). The anchor is identical on every
        # env, so the settled q is averaged over envs as well as over the last 30 steps.
        REST_T = torch.as_tensor(args_cli.right_anchor_q, dtype=torch.float32, device=env.device)
        qs = []
        for _ in range(150):
            obs, _, _, _, _ = env.step(torch.cat([a_right_hold, torch.zeros(env.num_envs, 6, device=env.device)], -1) if args_cli.d2_reach else torch.zeros(env.num_envs, 6, device=env.device))
            qs.append(robot.data.joint_pos[:, right_dof].clone())
        q_settled = torch.stack(qs[-30:]).mean(0).mean(0)
        comp = 2.0 * REST_T - q_settled
        right.cfg.fixed_anchor_cmd = tuple(float(v) for v in comp.cpu())
        RIGHT_CAL = {"q_settled_under_anchor": q_settled.cpu().numpy().tolist(), "cmd": list(right.cfg.fixed_anchor_cmd),
                     "sag_rad": (q_settled - REST_T).abs().max().item(), "settle_steps": 150}
        print(f"[right-arm] CALIBRATED: under the plain anchor the arm settled {RIGHT_CAL['sag_rad']:.4f} rad off it; "
              f"holding --right-anchor-cmd {' '.join(f'{v:.4f}' for v in right.cfg.fixed_anchor_cmd)}  (pin this)", flush=True)
        torch.manual_seed(args_cli.seed)                       # the TARGET draw of the restart matches a plain cell
        obs, _ = env.reset()                                    # the LEAF draw is now per-env draw 3, documented
        if args_cli.d2_reach:
            _park_right()
    ada = getattr(env, "v5s_student_adapter", None)
    if args_cli.d2_reach:
        import policy_loader
        from isaaclab.utils.math import combine_frame_transforms as _cft
        v5r = _v5r                                                                   # loaded before the seed (see the runner site)
        right_dof_r = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
        ee_id = robot.body_names.index("right_link6")
        # the hold command through v5-R's term = COMP (the compensated anchor command every D2 cell held), so the arm settles at REST as
        # before; joint 5 is clipped at 0.70 by the term (amendment 1). float32 like phase1b's q_norm(joint_pos) call.
        _comp = args_cli.right_anchor_cmd if isinstance(args_cli.right_anchor_cmd, (list, tuple)) and len(args_cli.right_anchor_cmd) == 6 else args_cli.right_anchor_q
        COMP_R = torch.tensor([float(v) for v in _comp], dtype=torch.float32, device=env.device)[None].expand(env.num_envs, 6).contiguous()
        a_right_hold = right.q_norm(COMP_R).clamp(-1.0, 1.0).to(torch.float32)
        assert env.action_manager.total_action_dim == 12, env.action_manager.total_action_dim
        print(f"[d2-reach] action dim 12 (right 6 | left 6); right hold command {a_right_hold[0].cpu().numpy().round(3).tolist()}")
        def true_target_w():
            return _cft(robot.data.root_pos_w, robot.data.root_quat_w, env.command_manager.get_command("right_ee_pose")[:, :3])[0]
        def reach_step_action(a_left, use_v5r):
            a_r = torch.where(use_v5r[:, None], policy_loader.act(v5r, obs["reacher"]).to(torch.float32) if bool(use_v5r.any()) else a_right_hold, a_right_hold)
            return torch.cat([a_r, a_left], -1)
    N = env.num_envs
    kmax = max(1, max(len(d) for d in env.ap0_discs_w))
    dcw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev)
    dnw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev); dnw[..., 2] = 1.0
    drw = torch.zeros((N, kmax), dtype=torch.float64, device=dev)
    for n in range(N):
        for k, d in enumerate(tuple(env.ap0_discs_w[n])):
            dcw[n, k] = torch.tensor(d.centre, device=dev); dnw[n, k] = torch.tensor(d.normal, device=dev); drw[n, k] = float(d.radius_m)

    def cam_frames():
        op, oq = _optical_frame_world_pose(env, body_name=CAM["body_name"], offset_pos=CAM["offset_pos"], offset_quat=CAM["offset_quat"])
        return op, matrix_from_quat(oq)

    def vf_now(p_cam, op, Rm):
        RT = Rm.transpose(1, 2).double()
        dc = torch.einsum("bij,bkj->bki", RT, dcw - op.double()[:, None, :])
        dn = torch.einsum("bij,bkj->bki", RT, dnw)
        return C.vf_perenv(p_cam.double(), dc, dn, drw, CAMSS, dtype=torch.float32)[0]

    # one-time validation of the vf evaluator against the literal label function
    op, Rm = cam_frames(); p_cam0, _, _ = mdp.camera_target_geometry(env, **CAM)
    RT = Rm.transpose(1, 2).double()
    dc0 = torch.einsum("bij,bkj->bki", RT, dcw - op.double()[:, None, :]); dn0 = torch.einsum("bij,bkj->bki", RT, dnw)
    v1, nv1, nf1 = C.vf_perenv(p_cam0.double(), dc0, dn0, drw, C.CAM1, dtype=torch.float64)
    pcn = p_cam0.double().cpu().numpy(); dcn = dc0.cpu().numpy(); dnn = dn0.cpu().numpy(); drn = drw.cpu().numpy()
    dmax, nmax = 0.0, 0
    for n in range(N):
        ds = tuple(occluders.LeafDisc(centre=dcn[n, k], normal=dnn[n, k], radius_m=float(drn[n, k])) for k in range(kmax) if drn[n, k] > 0)
        v_, nv_, nf_ = occluders.leaf_visible_fraction(synthetic.Sphere(pcn[n], C.R_T), ds, C.K_NP, (C.H_IMG, C.W_IMG))
        dmax = max(dmax, abs(v_ - float(v1[n]))); nmax = max(nmax, abs(nv_ - int(nv1[n])), abs(nf_ - int(nf1[n])))
    print(f"[vf] batched evaluator vs occluders.leaf_visible_fraction on {N} live configs: max|dvf| {dmax:.3e}, "
          f"max pixel-count difference {nmax}  {'PASS' if (dmax < 1e-12 and nmax == 0) else 'FAIL'}")
    if not (dmax < 1e-12 and nmax == 0):
        raise SystemExit("ABORT: vf evaluator")

    k_bridge, qdot_max_live, dt_sim = left.bridge_gains
    print(f"[bridge] k_bridge {k_bridge}, qdot_max {qdot_max_live}, dt_sim {dt_sim}")
    assert abs(qdot_max_live - QDOT_MAX) < 1e-9, (qdot_max_live, QDOT_MAX)
    osc = OSC(chain, lo[None, :].expand(N, 6).clone(), hi[None, :].expand(N, 6).clone(),
              c_env.double(), s_env.double(), dev, args_cli.j6 == "locked", J6_V5S, k_bridge, args_cli)
    LOG = {k: [] for k in ("theta", "in_view", "rng", "op", "q", "vf", "inter", "src", "frac_cbf", "a_absmax",
                           "q_right", "q_right_cmd", "root_pose", "tau_right", "inter_all", "cbf_env")}
    ctrl_start = SETTLE_STEPS
    if args_cli.mode == "latch":
        ctrl_start = SETTLE_STEPS + args_cli.latch_converge_steps
    if args_cli.mode == "handoff":
        rs = np.random.default_rng(args_cli.handoff_seed)
        ctrl_start = int(rs.integers(SETTLE_STEPS + 30, SETTLE_STEPS + 200))
    DIRECT = args_cli.reset_mode == "direct"
    if DIRECT:
        ctrl_start = 0                                   # STAGE-0 item 1: the driver owns step 0
    DUMP_T0 = max(ctrl_start - 1, 0)                     # the frame dumped/labelled as 'pre take-over'
    rec_end = ctrl_start + args_cli.recover_steps
    ret_end = rec_end + args_cli.return_steps
    total = args_cli.steps if args_cli.mode == "sweep" else min(args_cli.steps, ret_end + args_cli.post_steps)
    if args_cli.mode == "latch":
        total = min(args_cli.steps, ctrl_start + args_cli.latch_window)
    AP2 = args_cli.mode == "ap2"; D2 = False; REACH = False
    OBSV1 = None; FRAMELOG = None                         # Phase A holders; set inside the AP2 block when flagged
    if args_cli.target_source == "student" and not AP2:
        raise SystemExit("ABORT: --target-source student is defined for --mode ap2 only (the adapter must be installed)")
    if AP2:
        drive_end = ctrl_start + args_cli.ap2_steps
        total = drive_end + args_cli.ap2_post
        D2 = args_cli.best_return != "off"
        REACH = bool(args_cli.d2_reach)
        if REACH and not AP2: raise SystemExit("ABORT: --d2-reach is defined for --mode ap2 only")
        if D2 or REACH:
            D2_RET, D2_SET, D2_VER = args_cli.d2_return_steps, args_cli.d2_settle_steps, args_cli.d2_verify_steps
            total = drive_end + D2_RET + D2_SET + D2_VER + (args_cli.d2_reach_steps if REACH else 0)
            REACH_START = drive_end + D2_RET + D2_SET + D2_VER
            if REACH:
                print(f"[d2-reach] v5-R {args_cli.d2_reach}: reach window {args_cli.d2_reach_steps} decisions from k={REACH_START - ctrl_start} (D2 {'on' if D2 else 'OFF (comparator)'})")
            print(f"[d2] --best-return {args_cli.best_return}: TIMEOUT envs return {D2_RET} -> settle {D2_SET} -> verify {D2_VER} decisions "
                  f"(total rows {total - ctrl_start}); stopped envs hold as today")
        assert total <= args_cli.steps, (total, args_cli.steps)
        drv = Driver(args_cli.driver, N, dev, dt, A * V_MAX, seed=args_cli.seed, T=total - ctrl_start)
        if args_cli.driver == "random":
            print(f"[driver] random: per-env SeedSequence([seed {args_cli.seed}, {C.RANDOM_DRIVER_TAG}, env]) heading table {tuple(drv.phi_tab.shape)}, resampled every step")
        if args_cli.log_obs_v1:
            import rl_ap_obs_spec_v1 as OBSV1_SPEC
            OBSV1 = OBSV1_SPEC.ObsV1Online(N); OBSV1_X = []; OBSV1_RUN = []; OBSV1_MISMATCH = 0; OBSV1_CHECKED = True
        if args_cli.log_frame:
            FRAMELOG = {k: [] for k in ("dir_true_w", "dir_student_w", "src")}
        exited = torch.zeros(N, dtype=torch.bool, device=dev)
        q_hold = torch.zeros(N, 6, dtype=torch.float64, device=dev)       # item 3: the frozen stop configuration
        if D2:
            # D2 BEST store: 3 slots per env, (c_hat, adapter row, q); claim-gated store + all-frames fallback store
            NEG = torch.full((N, 3), -1.0, dtype=torch.float64, device=dev)
            bs_c, bs_k, bs_q = NEG.clone(), torch.full((N, 3), -1, dtype=torch.long, device=dev), torch.zeros(N, 3, 6, dtype=torch.float64, device=dev)
            fs_c, fs_k, fs_q = NEG.clone(), torch.full((N, 3), -1, dtype=torch.long, device=dev), torch.zeros(N, 3, 6, dtype=torch.float64, device=dev)
            returning = torch.zeros(N, dtype=torch.bool, device=dev); q_best = torch.zeros(N, 6, dtype=torch.float64, device=dev)
            best_k = torch.full((N,), -1, dtype=torch.long, device=dev); best_c = torch.full((N,), float("nan"), dtype=torch.float64, device=dev)
            best_fallback = torch.zeros(N, dtype=torch.bool, device=dev); return_reached = torch.zeros(N, dtype=torch.bool, device=dev)
            verify_fire = torch.zeros(N, dtype=torch.bool, device=dev); verify_fire_k = torch.full((N,), -1, dtype=torch.long, device=dev)
            store_excluded = torch.zeros(N, dtype=torch.long, device=dev)      # amendment 2: qualifying claim frames refused for being outside the envelope
            q_ret_cmd = torch.zeros(N, 6, dtype=torch.float64, device=dev)     # amendment 3: the ramped return command
            def _store_insert(sc, sk, sq, m, c, kk, q):
                """insert (c, kk, q) for envs m into the 3-slot store where c >= the slot minimum (ties -> later frame wins)"""
                jmin = sc.argmin(dim=1); cmin = sc.gather(1, jmin[:, None]).squeeze(1)
                ins = m & (c >= cmin); ids = torch.nonzero(ins).flatten()
                if ids.numel():
                    sc[ids, jmin[ids]] = c[ids]; sk[ids, jmin[ids]] = kk; sq[ids, jmin[ids]] = q[ids]
        reenter_run = torch.zeros(N, dtype=torch.long, device=dev); n_reenter = 0; reenter_steps = []
        exit_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        # the TRUE exit is recorded whatever stops the drive, so the rows stay comparable (STEP52 (b))
        true_exited = torch.zeros(N, dtype=torch.bool, device=dev)
        true_exit_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        vfh_run = torch.zeros(N, dtype=torch.long, device=dev)
        start_vf = None; last_dop = torch.zeros(N, 3, dtype=torch.float64, device=dev)
        AP2LOG = {k: [] for k in ("p_cam", "claim_run", "latched", "v_cmd", "v_exec", "dirs", "amp", "dop", "exited",
                                  "rdot_cmd", "rdot_exec", "r_star")}
        if D2:
            AP2LOG["hold_run"] = []; AP2LOG["verify_fire"] = []; AP2LOG["returning"] = []
        if REACH:
            AP2LOG["reach_err"] = []; AP2LOG["reach_active"] = []
            reach_hold = torch.zeros(N, dtype=torch.long, device=dev); reached_at = torch.full((N,), -1, dtype=torch.long, device=dev)
            err_at_reached = torch.full((N,), float("nan"), dtype=torch.float64, device=dev); latch_k = torch.full((N,), -1, dtype=torch.long, device=dev)
            latch_est_root = torch.full((N, 3), float("nan"), dtype=torch.float64, device=dev)
            def d2_latch(ids, k):
                """the D2 acceptance -> the adapter's latch fields (what LatchedEstimator reads) + the mask; delivered estimate = mean of the
                last 10 pushed p_est_root rows (the same window the offline scorer uses)"""
                if ids.numel() == 0: return
                P10 = np.stack(ada._acc["p_est_root"][-10:]).astype(np.float64)          # (10, N, 3), root frame; _push stores numpy
                est = torch.as_tensor(P10.mean(0), device=dev)[ids]
                ada.latched[ids] = True; ada.latched_point_root[ids] = est.to(ada.latched_point_root.dtype)
                env.d2_latch_ok[ids] = True; latch_k[ids] = k; latch_est_root[ids] = est
        print(f"[ap2] driver {args_cli.driver}  drive {ctrl_start}->{drive_end}, hold ->{total}; exit vf >= {args_cli.exit_vf}; "
              f"detector = {args_cli.exit_claims} consecutive claims; K = {args_cli.leaf_k} ({args_cli.leaf_place}{_BANDSTR})")

        def oracle_probe(op, Rm, p_cam, rt, up, vf_cur, radii=None):
            """The label's own vf (x{SS} raster, same evaluator, same discs) at 16 directions x {2, 5} cm on the
            tangent plane. The probe camera is TRANSLATED and rotated by the minimal rotation that takes the
            current target ray to the new one, so the target keeps its pixel and roll is preserved -- the
            executor's pointing is slow (theta stays 16-20 deg while driving, STEP49 §2.2), so a probe that
            re-pointed AT the target would score a pose the executor never reaches. At radius 0 the probe pose
            is the current pose exactly, which is the self-check run at take-over. Returns the best world
            direction and whether it beats the current vf."""
            radii = RADII if radii is None else radii
            B = op.shape[0]; P = NDIR * len(radii)
            th = torch.arange(NDIR, dtype=torch.float64, device=dev) * (2 * math.pi / NDIR)
            d2 = torch.stack([torch.cos(th), torch.sin(th)], -1)                                   # (NDIR,2)
            d1 = d2[None, :, 0, None] * rt[:, None, :] + d2[None, :, 1, None] * up[:, None, :]       # (B,NDIR,3)
            d_w = d1[:, None].expand(B, len(radii), NDIR, 3).reshape(B, P, 3)
            rad = torch.tensor(radii, dtype=torch.float64, device=dev)[:, None].expand(len(radii), NDIR).reshape(P)
            Rm = Rm.double(); op = op.double(); p_cam = p_cam.double()
            p_tgt_w = op + torch.einsum("bij,bj->bi", Rm, p_cam)
            opp = op[:, None] + rad[None, :, None] * d_w                                            # (B,P,3)
            f = p_tgt_w[:, None] - opp; fh = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            f0 = p_tgt_w - op; fh0 = (f0 / f0.norm(dim=-1, keepdim=True).clamp(min=1e-12))[:, None].expand(B, P, 3)
            v = torch.cross(fh0, fh, dim=-1); c = (fh0 * fh).sum(-1)
            Kx = torch.zeros(B, P, 3, 3, dtype=torch.float64, device=dev)
            Kx[..., 0, 1] = -v[..., 2]; Kx[..., 0, 2] = v[..., 1]; Kx[..., 1, 0] = v[..., 2]
            Kx[..., 1, 2] = -v[..., 0]; Kx[..., 2, 0] = -v[..., 1]; Kx[..., 2, 1] = v[..., 0]
            I3 = torch.eye(3, dtype=torch.float64, device=dev)
            R_al = I3 + Kx + (Kx @ Kx) / (1.0 + c).clamp(min=1e-6)[..., None, None]
            Rp = R_al @ Rm[:, None]                                                                 # (B,P,3,3)
            RT = Rp.transpose(-1, -2)
            c_cam = torch.einsum("bpij,bpj->bpi", RT, f)
            dc = torch.einsum("bpij,bpkj->bpki", RT, dcw[:, None] - opp[:, :, None])
            dn = torch.einsum("bpij,bkj->bpki", RT, dnw)
            Kd = dcw.shape[1]
            vf, _, nf = C.vf_perenv(c_cam.reshape(-1, 3), dc.reshape(-1, Kd, 3), dn.reshape(-1, Kd, 3),
                                    drw[:, None].expand(B, P, Kd).reshape(-1, Kd), CAMSS, dtype=torch.float32)
            vf = vf.reshape(B, P); nf = nf.reshape(B, P)
            best = vf.argmax(1)                                    # first max: the 2 cm ring comes first, so ties go near
            if radii is RADII and not hasattr(oracle_probe, "checked"):
                # self-check: with the radii forced to 0 every probe pose IS the current pose, so the probe's vf
                # must equal the rollout's own vf of that state (same evaluator, same discs, same raster)
                oracle_probe.checked = True
                vf0, nf0 = oracle_probe(op, Rm, p_cam, rt, up, vf_cur, radii=(0.0, 0.0))[2:4]
                # The bar is in PIXELS: c_cam comes back as R^T R p_cam, which differs from p_cam at 1e-16, and a
                # footprint pixel sitting on the sphere's silhouette can flip -- one pixel of an 8,000-px x4
                # footprint is 1.2e-4 of vf (measured at 128 envs; the 8-env smoke passed a 1e-6 bar by luck).
                dpx = float(((vf0 - vf_cur[:, None].float()).abs() * nf0.float()).max())
                print(f"[oracle] probe self-check at radius 0 on {B} envs x {P} poses: max|dvf|*n_fp {dpx:.3f} px  "
                      f"{'PASS' if dpx <= 1.5 else 'FAIL'}")
                if dpx > 1.5:
                    raise SystemExit("ABORT: oracle probe frame")
            return d_w[torch.arange(B, device=dev), best], vf.max(1).values > vf_cur, vf, nf
    dump_set = None; dumped = {}; view = None
    if AP2 and (args_cli.dump_envs or args_cli.viewer):
        from PIL import Image, ImageDraw
        (out / "frames").mkdir(exist_ok=True)
        UP = 3

        def annotate(n, k, rgb, pcn, vf_, u_s, v_s, ch, cr, lat, vfh):
            """One annotated wrist frame: what the student SEES, with the truth written on it."""
            if True:
                im = Image.fromarray(rgb[n]).resize((rgb.shape[2] * UP, rgb.shape[1] * UP), Image.NEAREST)
                d = ImageDraw.Draw(im)
                zc = max(float(pcn[n, 2]), 1e-6); ut = pcn[n, 0] / zc * C.CAM1[0] + C.CAM1[2]; vt = pcn[n, 1] / zc * C.CAM1[1] + C.CAM1[3]
                d.ellipse([ut * UP - 9, vt * UP - 9, ut * UP + 9, vt * UP + 9], outline=(255, 255, 0), width=2)            # TRUE target
                d.line([u_s[n] * UP - 8, v_s[n] * UP, u_s[n] * UP + 8, v_s[n] * UP], fill=(0, 255, 255), width=2)          # student keypoint
                d.line([u_s[n] * UP, v_s[n] * UP - 8, u_s[n] * UP, v_s[n] * UP + 8], fill=(0, 255, 255), width=2)
                if k >= 0 and AP2LOG["v_cmd"]:
                    vc = float(AP2LOG["v_cmd"][-1][n]); ve = float(AP2LOG["v_exec"][-1][n]); dr = AP2LOG["dirs"][-1][n]
                    ratio = ve / vc if vc > 0 else float("nan"); head = math.degrees(math.atan2(float(dr[1]), float(dr[0]))) % 360
                    ex_ = bool(exited[n]); es = int(exit_step[n])
                    rc = float(AP2LOG["rdot_cmd"][-1][n]) * 1000.0; re_ = float(AP2LOG["rdot_exec"][-1][n]) * 1000.0
                else:
                    ratio, head, ex_, es, rc, re_ = float("nan"), float("nan"), False, -1, float("nan"), float("nan")
                reg = "CLEAR" if vf_[n] >= 0.90 else ("HIDDEN" if vf_[n] <= 0.10 else "PARTIAL")
                vh = float(vfh[n]) if vfh is not None else float("nan")
                lines = [f"env {n}  k={k:+d}  {reg}  vf={vf_[n]:.2f}  vf_hat={vh:.2f}",
                         f"c_hat={ch[n]:.2f} claims={cr[n]:d}{' LATCHED' if lat[n] else ''}",
                         (f"cmd {head:.0f}deg  exec/cmd={ratio:.2f}{'  BLOCKED' if ratio < 0.01 else ''}" if k >= 0 and not ex_ else
                          (f"STOP at k={es} ({args_cli.stop_rule}), holding" if ex_ else "v5-S settle (pre take-over)")),
                         f"radial cmd {rc:+.1f} / exec {re_:+.1f} mm/s"]
                if D2 and k >= 0:
                    if k < args_cli.ap2_steps:
                        nb = int((bs_k[n] >= 0).sum()); lines.append(f"D2 SEARCH  best-store {nb}/3 claim frames" + (f"  top c_hat {float(bs_c[n].max()):.2f} @row {int(bs_k[n][bs_c[n].argmax()])}" if nb else ""))
                    elif bool(returning[n]):
                        ph_ = ("RETURN" if k < args_cli.ap2_steps + D2_RET else ("SETTLE" if k < args_cli.ap2_steps + D2_RET + D2_SET else "VERIFY"))
                        dqn = float((q_meas[n] - q_best[n]).abs().max()); vr = int(vfh_run[n])
                        lines.append(f"D2 {ph_}  to BEST row {int(best_k[n])} (c_hat {float(best_c[n]):.2f}{', FALLBACK' if bool(best_fallback[n]) else ''})  |dq| {dqn:.3f} rad")
                        if ph_ == "VERIFY":
                            lines.append(f"verify hold {vr}/{args_cli.stop_hold}  rule: claim & vf_hat in [{max(args_cli.d2_verify_vf_hat_lo, 0.0) if args_cli.d2_verify_vf_hat_lo >= 0 else args_cli.stop_vf_hat:.2f}, {args_cli.stop_vf_hat_max}]" + ("  ** VERIFIED **" if bool(verify_fire[n]) else ""))
                    elif bool(exited[n]):
                        lines.append("D2: stopped during search (no return needed)")
                y = 2
                for s_ in lines:
                    d.text((3, y), s_, fill=(0, 0, 0)); d.text((2, y - 1), s_, fill=(255, 255, 255)); y += 12
                return im

        def frame_inputs():
            rgb = env.scene["wrist_cam"].data.output["rgb"][..., :3].cpu().numpy()
            last = ada.last
            return (rgb, p_cam.double().cpu().numpy(), LOG["vf"][-1].numpy(), last["u"].cpu().numpy(), last["v"].cpu().numpy(),
                    last["c_hat"].cpu().numpy(), ada._claim_run.cpu().numpy(), ada.latched.cpu().numpy(),
                    ada.last_vf_hat.cpu().numpy() if ada.last_vf_hat is not None else None)

        def dump_frame(t, k):
            fi = frame_inputs()
            for n in dump_set:
                p = out / "frames" / f"env{n:03d}_k{k + 1:04d}.png"
                annotate(n, k, *fi).save(p); dumped.setdefault(n, []).append((k, p))
                if args_cli.record_third:
                    Image.fromarray(env.scene["third_cam"].data.output["rgb"][n, ..., :3].cpu().numpy()).save(out / "frames" / f"third_env{n:03d}_k{k + 1:04d}.png")

        if args_cli.viewer:
            import matplotlib; matplotlib.use("TkAgg", force=True)
            import matplotlib.pyplot as plt
            plt.ion(); vfig, vax = plt.subplots(figsize=(9.0, 5.4)); vax.axis("off")
            view = {"esc": False, "env": 0 if args_cli.viewer_env == "partial" else int(args_cli.viewer_env), "im": None, "t_wall": None}
            vfig.canvas.mpl_connect("key_press_event", lambda e: view.__setitem__("esc", True) if e.key == "escape" else None)
            vfig.canvas.mpl_connect("close_event", lambda e: view.__setitem__("esc", True))
            try: vfig.canvas.manager.set_window_title("AP-2 live -- wrist camera (yellow ring = TRUE target, cyan = student)   [ESC stops]")
            except Exception: pass

            def view_update(t, k):
                n = view["env"]; im = np.asarray(annotate(n, k, *frame_inputs()))
                if view["im"] is None:
                    view["im"] = vax.imshow(im)
                else:
                    view["im"].set_data(im)
                vfig.canvas.draw_idle(); vfig.canvas.flush_events()

            def view_park(n):
                o = env.scene.env_origins[n].cpu().numpy()
                env.sim.set_camera_view(tuple((np.array(cfg.viewer.eye) + o).tolist()), tuple((np.array(cfg.viewer.lookat) + o).tolist()))
            print(f"[viewer] on {os.environ.get('DISPLAY')}; {N} envs; wrist window on env {view['env']} (switches to the first PARTIAL env at take-over"
                  f" if --viewer-env partial); real time x {args_cli.viewer_slow}; ESC in the wrist window stops.", flush=True)

        def sheets():
            for n, fr in dumped.items():
                pick = [fr[int(round(i))] for i in np.linspace(0, len(fr) - 1, min(12, len(fr)))]
                ims = [Image.open(p) for _, p in pick]; w, h = ims[0].size
                sh = Image.new("RGB", (4 * w, 3 * h + 16), (30, 30, 30)); d = ImageDraw.Draw(sh)
                d.text((4, 2), f"env {n}  driver {args_cli.driver}  A {A}  K {args_cli.leaf_k}  seed {args_cli.seed}  start vf {float(start_vf[n]):.2f}  "
                               f"exit k {int(exit_step[n])}  yellow ring = TRUE target, cyan cross = student keypoint", fill=(255, 255, 255))
                for i, im in enumerate(ims):
                    sh.paste(im, ((i % 4) * w, 16 + (i // 4) * h))
                sh.save(out / f"sheet_env{n:03d}.png")
            print(f"  wrote {len(dumped)} contact sheets to {out}")
    R0 = None; v_real = []; ret_done = None; RD = {"cmd": [], "exec": [], "r_star": []}
    print(f"[phase] control from step {ctrl_start}" + (f"; RECOVER->{rec_end}, J6 return->{ret_end}, v5-S->{total}" if args_cli.mode == "handoff" else ""))

    with torch.inference_mode():
        START = None
        VF0 = None
        if DIRECT:
            # ---- STAGE-0 items 4/5/14: relaxed validity at the ACTUAL start state, per-env re-reset of the
            # rejected, every metric recorded, nothing dropped. The scene identity (left q, target, leaf) is
            # re-drawn as a whole by the env's own _reset_idx; only the accept/reject decision lives here.
            COS_FOV_ = COS_FOV
            band_lo, band_hi = RAY_BAND
            R_LO, R_HI = args_cli.start_range_m
            th_e = torch.arange(NDIR, dtype=torch.float64, device=dev) * (2 * math.pi / NDIR)
            reasons_hist = {}; tries = torch.zeros(N, dtype=torch.long, device=dev); accepted = torch.zeros(N, dtype=torch.bool, device=dev)
            def _refresh_discs(ids_np):
                for n in ids_np:
                    dd = tuple(env_w.ap0_discs_w[n])
                    for k_, d in enumerate(dd):
                        dcw[n, k_] = torch.tensor(d.centre, device=dev); dnw[n, k_] = torch.tensor(d.normal, device=dev); drw[n, k_] = float(d.radius_m)
            def _start_metrics():
                q_ = robot.data.joint_pos[:, left_dof].double()
                p_cam_, cos_a_, th_ = mdp.camera_target_geometry(env, **CAM)
                op_, Rm_ = cam_frames()
                vf_ = vf_now(p_cam_, op_, Rm_).double()
                rng_ = p_cam_.double().norm(dim=-1)
                lp_, rp_ = robot.data.body_pos_w[:, li], robot.data.body_pos_w[:, ri]
                clr_ = (lp_.unsqueeze(2) - rp_.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values.double()
                # executable fraction: the (o) G-row rule on 16 tangent directions at THIS q
                T_, Jv_, Jw_ = chain.forward(q_)
                fh_w_ = torch.einsum("bij,bj->bi", Rm_.double(), p_cam_.double()); fh_w_ = fh_w_ / fh_w_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                zw_ = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
                rt_ = torch.cross(fh_w_, zw_.expand(N, 3), dim=-1); rt_ = rt_ / rt_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                up_ = torch.cross(rt_, fh_w_, dim=-1); up_ = up_ / up_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                dw_ = torch.cos(th_e)[None, :, None] * rt_[:, None, :] + torch.sin(th_e)[None, :, None] * up_[:, None, :]
                ex_ = torch.stack([C.wall_project(Jv_, Jw_, rt_, up_, q_, osc.lo, osc.hi, dw_[:, i], args_cli.rho, args_cli.lam,
                                                  args_cli.wall_margin, osc.ncols)[0].norm(dim=-1) for i in range(NDIR)], dim=1)   # executed |v| per dir, cmd |v| = 1
                exec_frac_ = (ex_ > args_cli.start_exec_bar).double().mean(1)
                ob_ = obs["policy"] if isinstance(obs, dict) and "policy" in obs else obs
                obs_ok_ = torch.isfinite(ob_).all(dim=1) if torch.is_tensor(ob_) else torch.ones(N, dtype=torch.bool, device=dev)
                return dict(q=q_, p_cam=p_cam_, cos_a=cos_a_, theta=th_, op=op_, Rm=Rm_, vf=vf_, rng=rng_, clr=clr_, exec_frac=exec_frac_, obs_ok=obs_ok_, rt=rt_, up=up_)
            # STAGE-0b item B: assign each env its target stratum by INDEX, so the quota is exact rather
            # than sampled, and tell the env which pool to draw from.
            STRATA_EDGES = (0.0, 0.7, 0.9, 1.01)
            want_stratum = None
            if args_cli.start_strata is not None:
                fr = np.asarray(args_cli.start_strata, dtype=np.float64); fr = fr / fr.sum()
                counts = np.floor(fr * N).astype(int); counts[-1] = N - counts[:-1].sum()
                want_stratum = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
                draw_of = {0: sa.DRAW_3J, 1: sa.DRAW_2J, 2: sa.DRAW_PLAIN}
                env_w.ap0_draw_type = np.array([draw_of[int(w)] for w in want_stratum], dtype=np.int64)
                print(f"[strata] target {counts.tolist()} envs in [<0.7, 0.7-0.9, >=0.9]; "
                      f"pool sizes {env_w.build_wall_pools(osc.lo[0].cpu().numpy(), osc.hi[0].cpu().numpy())}", flush=True)
                env.unwrapped._reset_idx(torch.arange(N, device=dev))     # redraw every env from its stratum's pool
                if env.unwrapped.sim.has_rtx_sensors():
                    env.unwrapped.sim.render()
                env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
                obs = env.observation_manager.compute()
                _refresh_discs(np.arange(N))
            last_reason = [""] * N
            for attempt in range(args_cli.reset_max_tries + 1):
                m = _start_metrics()
                bad = {"vf_out_of_band": ~((m["vf"] >= band_lo) & (m["vf"] < band_hi)),
                       "no_ray_plan": torch.tensor([not bool(env_w.ap0_leaf_ray_ok[n]) for n in range(N)], device=dev),
                       "target_out_of_fov": ~(m["cos_a"] > COS_FOV_),
                       "inter_arm_clearance": m["clr"] < args_cli.start_clearance_m,
                       "range_out_of_band": ~((m["rng"] >= R_LO) & (m["rng"] <= R_HI)),
                       "no_executable_motion": m["exec_frac"] <= 0.0,
                       "obs_not_finite": ~m["obs_ok"]}
                if want_stratum is not None:
                    xf = m["exec_frac"].cpu().numpy()
                    got = np.digitize(xf, STRATA_EDGES[1:-1])           # 0: <0.7, 1: [0.7,0.9), 2: >=0.9
                    bad["wrong_stratum"] = torch.as_tensor(got != want_stratum, device=dev)
                rej = torch.zeros(N, dtype=torch.bool, device=dev)
                for nm_, msk in bad.items():
                    rej |= msk
                newly = rej & ~accepted
                accepted |= ~rej
                for n in torch.nonzero(newly).flatten().tolist():
                    rs = [nm_ for nm_, msk in bad.items() if bool(msk[n])]
                    last_reason[n] = "+".join(rs)
                    for r_ in rs: reasons_hist[r_] = reasons_hist.get(r_, 0) + 1
                if not bool(newly.any()) or attempt == args_cli.reset_max_tries:
                    break
                ids = torch.nonzero(newly).flatten()
                tries[ids] += 1
                env.unwrapped._reset_idx(ids)                        # a FRESH scene for those envs only
                if env.unwrapped.sim.has_rtx_sensors():
                    env.unwrapped.sim.render()
                env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
                obs = env.observation_manager.compute()          # `env` is the bare ManagerBasedRLEnv here
                _refresh_discs(ids.cpu().numpy())
            m = _start_metrics(); VF0 = m["vf"].float().cpu()
            # nearest-CLEAR on the episode's ACTUAL leaves (item 5), 1x raster, chunked
            arcs_ = torch.tensor([0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.14], dtype=torch.float64, device=dev)
            fr0_ = torch.zeros(1, dtype=torch.float64, device=dev)
            dirs_w_ = torch.cos(th_e)[None, :, None] * m["rt"][:, None, :] + torch.sin(th_e)[None, :, None] * m["up"][:, None, :]
            p_tgt_w_ = m["op"].double() + torch.einsum("bij,bj->bi", m["Rm"].double(), m["p_cam"].double())
            near_clear = torch.full((N,), float("nan"), dtype=torch.float64, device=dev)
            for c0 in range(0, N, 8):
                sl = slice(c0, min(N, c0 + 8))
                opp, Rm1, dist, _ = ap3_map.sphere_probe(m["op"][sl].double(), m["Rm"][sl].double(), p_tgt_w_[sl], dirs_w_[sl], arcs_, fr0_)
                B_, P_ = opp.shape[:2]
                RT1 = Rm1.transpose(-1, -2)
                c_cam1 = torch.einsum("bpij,bpj->bpi", RT1, p_tgt_w_[sl][:, None, :] - opp)
                dc1 = torch.einsum("bpij,bpkj->bpki", RT1, dcw[sl][:, None] - opp[:, :, None]); dn1 = torch.einsum("bpij,bpkj->bpki", RT1, dnw[sl][:, None].expand(B_, P_, -1, -1))
                vf1 = C.vf_perenv(c_cam1.reshape(B_ * P_, 3), dc1.reshape(B_ * P_, -1, 3), dn1.reshape(B_ * P_, -1, 3), drw[sl][:, None].expand(B_, P_, -1).reshape(B_ * P_, -1), C.CAM1, dtype=torch.float32)[0].reshape(B_, P_).double()
                clear1 = vf1 >= args_cli.exit_vf
                dist_c = torch.where(clear1, dist, torch.full_like(dist, float("inf"))).min(dim=1).values
                near_clear[sl] = torch.where(torch.isfinite(dist_c), dist_c, torch.full_like(dist_c, float("nan")))
            START = {"vf": VF0.numpy(), "range_m": m["rng"].cpu().numpy(), "in_fov": (m["cos_a"] > COS_FOV_).cpu().numpy(),
                     "clearance_m": m["clr"].cpu().numpy(), "exec_frac": m["exec_frac"].cpu().numpy(), "obs_finite": m["obs_ok"].cpu().numpy(),
                     "nearest_clear_m": near_clear.cpu().numpy(), "tries": tries.cpu().numpy(), "accepted": accepted.cpu().numpy(),
                     "reason": np.array(last_reason), "left_q": m["q"].cpu().numpy(), "leaf_vf_at_plan": np.asarray(env_w.ap0_leaf_ray_vf, dtype=np.float64)}
            n_acc = int(accepted.sum()); tot_tries = int(tries.sum())
            print(f"[direct-reset] accepted {n_acc}/{N} within {args_cli.reset_max_tries} tries; re-resets {tot_tries} "
                  f"(acceptance per draw {N / max(N + tot_tries, 1):.3f}); reasons {reasons_hist}", flush=True)
            print(f"[direct-reset] start vf med {np.median(START['vf']):.3f} [{START['vf'].min():.3f}, {START['vf'].max():.3f}] | range med {np.median(START['range_m']):.3f} m | "
                  f"clearance min {START['clearance_m'].min():.3f} m | exec_frac med {np.median(START['exec_frac']):.2f} | "
                  f"nearest-CLEAR med {np.nanmedian(START['nearest_clear_m']) * 100:.1f} cm (none within 14 cm: {int(np.isnan(START['nearest_clear_m']).sum())})", flush=True)
        for t in range(total):
            q_meas = robot.data.joint_pos[:, left_dof].double()
            p_cam_pre, _, _ = mdp.camera_target_geometry(env, **CAM)
            op_pre, Rm_pre = cam_frames()
            # The chain works in the ROOT frame; `p_cam` is frame-free, so lift it with FK(q_meas),
            # never with the world pose (env origins would put the target 12 m away).
            T_meas = chain.forward(q_meas)[0]
            p_tgt = torch.einsum("bij,bj->bi", T_meas[:, :3, :3], p_cam_pre.double()) + T_meas[:, :3, 3]
            fh_w = torch.einsum("bij,bj->bi", Rm_pre.double(), p_cam_pre.double())
            fh_w = fh_w / fh_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            fh_w_true, fh_w_stu = fh_w, None
            if args_cli.target_source == "student" or FRAMELOG is not None:
                # A4: the adapter's fed bearing (unit, optical frame; LIVE | BRIDGE | PRIOR exactly as deployment provides it)
                b_opt = getattr(ada, "last_b_out", None)
                if b_opt is None:
                    raise SystemExit("ABORT: the adapter has not produced b_out yet (last_b_out missing)")
                b_opt = b_opt.double()
                fh_w_stu = torch.einsum("bij,bj->bi", Rm_pre.double(), b_opt)
                fh_w_stu = fh_w_stu / fh_w_stu.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            if args_cli.target_source == "student":
                # direction from the student, RANGE kept privileged: the OSC receives a point at the TRUE range along the
                # student's ray, so R, R0, the range barrier and the rate CBF are unchanged in law; only fh/rt/up move.
                p_cam_root = T_meas[:, :3, 3]
                fh_r = torch.einsum("bij,bj->bi", T_meas[:, :3, :3], b_opt)
                fh_r = fh_r / fh_r.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                R_true = (p_tgt - p_cam_root).norm(dim=-1, keepdim=True)
                p_tgt = p_cam_root + R_true * fh_r
                fh_w = fh_w_stu
            if (t < ctrl_start or (args_cli.mode == "handoff" and t >= ret_end)
                    or (args_cli.mode == "latch" and args_cli.controller == "v5s")):
                a = policy(obs); src = 0
                if args_cli.mode == "latch" and t == ctrl_start and ada is not None:
                    ada.reset()                    # the latch clock starts at take-over in BOTH rows
            else:
                if t == ctrl_start:
                    osc.reset(q_meas); R0 = p_cam_pre.double().norm(dim=-1, keepdim=True)
                nj6 = None; amp = A
                if args_cli.mode == "handoff" and t >= rec_end:
                    amp = 0.0; nj6 = J6_V5S; src = 2
                else:
                    src = 1
                if args_cli.mode == "latch" and t == ctrl_start and ada is not None:
                    ada.reset()
                if AP2:
                    k = t - ctrl_start
                    vf_prev = (LOG["vf"][-1] if LOG["vf"] else VF0).double().to(dev)   # the last RENDERED state's label (VF0 = the accepted start, direct mode)
                    dvf_prev = (LOG["vf"][-1] - (LOG["vf"][-2] if len(LOG["vf"]) >= 2 else VF0)).double().to(dev) if k > 0 else torch.zeros(N, dtype=torch.float64, device=dev)
                    if k == 0:
                        start_vf = vf_prev.clone(); ada.reset()
                    if OBSV1 is not None:
                        # A1: o_k = (perception after action k-1 = the adapter's live attributes, action k-1, its wall-pass
                        # ratio, stop state) -- exactly what a deployed policy reads at this decision. k = 0 uses s_0.
                        _prev = (AP2LOG["dirs"][-1], AP2LOG["v_cmd"][-1], AP2LOG["v_exec"][-1]) if k > 0 else (None, None, None)
                        OBSV1_X.append(OBSV1.step(ada.last_b_out, ada.last_r_out, ada.last_c_hat, ada.last_claim, ada.last_vf_hat,
                                                  ada._claim_run, ada.latched, ada.last_src, *_prev))
                        OBSV1_RUN.append(OBSV1.stop_run.copy())
                    # THE STOP, one step latent (like every signal here): the driver stops the env and the
                    # OSC holds it at A = 0. The TRUE exit is recorded on every row regardless, so success
                    # stays a statement about the world and only the STOP changes between rows.
                    true_new = (~true_exited) & (vf_prev >= args_cli.exit_vf)
                    if bool(true_new.any()):
                        tid = torch.nonzero(true_new).flatten()
                        true_exit_step[tid] = k; true_exited[tid] = True
                    if args_cli.stop_rule == "true_vf":
                        stop_sig = vf_prev >= args_cli.exit_vf
                    elif args_cli.stop_rule == "claim":
                        stop_sig = ada._claim_run >= args_cli.exit_claims
                    else:
                        vfh = ada.last_vf_hat
                        if vfh is None:
                            raise SystemExit("ABORT: --stop-rule vf_hat needs a --student-spec with vf_hat_diag")
                        hot_ = torch.isfinite(vfh) & (vfh >= args_cli.stop_vf_hat) & (vfh <= args_cli.stop_vf_hat_max)
                        if args_cli.stop_gate == "claim":
                            hot_ = hot_ & ada.last_claim                            # AP-3.2 (c)
                        if D2 and args_cli.d2_verify_vf_hat_lo >= 0.0 and bool(returning.any()):
                            hot_v = torch.isfinite(vfh) & (vfh >= args_cli.d2_verify_vf_hat_lo) & (vfh <= args_cli.stop_vf_hat_max)
                            if args_cli.stop_gate == "claim":
                                hot_v = hot_v & ada.last_claim
                            hot_ = torch.where(returning, hot_v, hot_)           # returning envs count under the VERIFY rule
                        vfh_run = torch.where(hot_, vfh_run + 1, torch.zeros_like(vfh_run))
                        stop_sig = vfh_run >= args_cli.stop_hold
                        if OBSV1 is not None:
                            if (args_cli.stop_gate == "claim" and args_cli.stop_vf_hat == OBSV1_SPEC.STOP_VF_LO
                                    and args_cli.stop_vf_hat_max == OBSV1_SPEC.STOP_VF_HI):
                                OBSV1_MISMATCH += int((OBSV1.stop_run != vfh_run.cpu().numpy()).sum())   # A1: o_k's stop_run == the (p) hold counter
                            elif OBSV1_CHECKED:
                                OBSV1_CHECKED = False
                                print("[obs_v1] WARNING: this run's stop flags differ from the frozen (p) constants; stop_hot/stop_run_norm "
                                      "describe the FROZEN predicate, not this run's stop, and the cross-check is NOT performed")
                    new_exit = (~exited) & stop_sig
                    if D2:
                        # STEP103 §4 / STEP106: RETURNING envs never take the search STOP (it fired mid-return on claim views passed
                        # on the way back, setting exited/q_hold and resetting the adapter's latch clock); their verify is `verify_fire`.
                        new_exit = new_exit & ~returning
                    if REACH:
                        # D2-2 amendment 4: no NEW search stop after the drive budget in either arm -- a late stop is outside the contract's
                        # budget and must not feed v5-R (the OFF arm's 'timeouts' were latching this way: 27/186 in the as-registered run).
                        new_exit = new_exit & (k < args_cli.ap2_steps)
                    if bool(new_exit.any()):
                        ids = torch.nonzero(new_exit).flatten()
                        exit_step[ids] = k; exited[ids] = True
                        q_hold[ids] = q_meas[ids]                                  # item 3: freeze the stop configuration
                        if k > 0:
                            ada.reset(env_ids=ids)                                 # the latch clock restarts at the exit
                        if REACH:
                            d2_latch(ids, k)                                       # D2-2: the search stop IS the latch v5-R reads
                    if D2:
                        if 1 <= k < args_cli.ap2_steps and ada.last_c_hat is not None:
                            # (q_meas, ada.last_*) is the consistent (pose, perception) pair for adapter row k-1
                            cval = ada.last_c_hat.double(); live_m = ~exited & torch.isfinite(cval)
                            # amendment 2: only frames whose joint vector is COMMANDABLE through the action envelope may enter a store
                            in_env = (((q_meas - osc.c) / osc.s).abs() <= 1.0).all(dim=1)
                            store_excluded += (live_m & ada.last_claim & ~in_env).long()
                            _store_insert(bs_c, bs_k, bs_q, live_m & ada.last_claim & in_env, cval, k - 1, q_meas)
                            _store_insert(fs_c, fs_k, fs_q, live_m & in_env, cval, k - 1, q_meas)
                        if k == args_cli.ap2_steps:
                            returning = ~exited                                    # TIMEOUT envs only; stopped envs untouched
                            has_claim = (bs_k >= 0).any(dim=1)
                            jb = torch.where(has_claim[:, None], bs_k, fs_k).argmax(dim=1)          # most recent of the top-3
                            src_q = torch.where(has_claim[:, None, None], bs_q, fs_q); src_c = torch.where(has_claim[:, None], bs_c, fs_c); src_k = torch.where(has_claim[:, None], bs_k, fs_k)
                            qb = src_q.gather(1, jb[:, None, None].expand(N, 1, 6)).squeeze(1)
                            if args_cli.best_return == "inplace":
                                qb = q_meas.clone()
                            q_best = torch.where(returning[:, None], qb, q_best); best_fallback = returning & ~has_claim
                            q_ret_cmd = torch.where(returning[:, None], q_meas, q_ret_cmd)   # the ramp starts from where the arm is
                            best_k = torch.where(returning, src_k.gather(1, jb[:, None]).squeeze(1), best_k); best_c = torch.where(returning, src_c.gather(1, jb[:, None]).squeeze(1), best_c)
                            print(f"[d2] k={k}: {int(returning.sum())} TIMEOUT envs return ({int(best_fallback.sum())} fallback, no claim frame); "
                                  f"best row p50 {float(best_k[returning].double().median()) if returning.any() else float('nan'):.0f}")
                        if k == args_cli.ap2_steps + D2_RET:
                            return_reached = returning & ((q_meas - q_best).abs().max(dim=1).values <= 0.02)
                            print(f"[d2] return window over: reached (max|dq| <= 0.02 rad) {int(return_reached.sum())}/{int(returning.sum())}")
                        if k == args_cli.ap2_steps + D2_RET + D2_SET:
                            vfh_run = torch.where(returning, torch.zeros_like(vfh_run), vfh_run)   # the verify window starts with a clean counter
                            print(f"[d2] verify window starts at k={k}; hold counter reset on {int(returning.sum())} envs")
                        if k > args_cli.ap2_steps + D2_RET + D2_SET:
                            nf = returning & ~verify_fire & (vfh_run >= args_cli.stop_hold)
                            if REACH:
                                # D2-2 amendment 5: the verify fire is bounded to the verify window -- a fire inside the reach window (k=1169 on 22345 env 0
                                # in D2-2a) latched late and gave v5-R 220 decisions. The frozen D2 cells had 790 rows, so this could not occur there.
                                nf = nf & (k <= args_cli.ap2_steps + D2_RET + D2_SET + D2_VER)
                            verify_fire = verify_fire | nf; verify_fire_k = torch.where(nf, torch.full_like(verify_fire_k, k), verify_fire_k)
                            if REACH and bool(nf.any()):
                                d2_latch(torch.nonzero(nf).flatten(), k)           # D2-2: the verify fire IS the latch v5-R reads
                    zw = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
                    rt_w = torch.cross(fh_w, zw.expand(N, 3), dim=-1); rt_w = rt_w / rt_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    up_w = torch.cross(rt_w, fh_w, dim=-1); up_w = up_w / up_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    probe = ((lambda rt_, up_, vf_: oracle_probe(op_pre, Rm_pre, p_cam_pre, rt_, up_, vf_))
                             if args_cli.driver in ("oracle", "planner") else None)
                    exec_w = None
                    if args_cli.driver == "planner" and k % args_cli.oracle_every == 0:
                        # what the executor can execute along each probe direction, at THIS q: the (o)
                        # G-row rule, the same call the executor makes on the commanded velocity.
                        _, Jv_e, Jw_e = chain.forward(q_meas)
                        th_e = torch.arange(NDIR, dtype=torch.float64, device=dev) * (2 * math.pi / NDIR)
                        dw_e = (torch.cos(th_e)[None, :, None] * rt_w[:, None, :]
                                + torch.sin(th_e)[None, :, None] * up_w[:, None, :])
                        exec_w = torch.stack([C.wall_project(Jv_e, Jw_e, rt_w, up_w, q_meas, osc.lo, osc.hi,
                                                             dw_e[:, i], args_cli.rho, args_cli.lam,
                                                             args_cli.wall_margin, osc.ncols)[0].norm(dim=-1)
                                              for i in range(NDIR)], dim=1)
                    if args_cli.driver == "policy":
                        drv.obs_row = OBSV1_X[-1]                      # o_k, assembled above by the same code the training env uses
                    dirs = drv.command(k, vf_prev, last_dop, dvf_prev, rt_w, up_w, probe, exec_w)
                    if FRAMELOG is not None:
                        # A4: the same 2-D command expanded in BOTH world bases (rt = fh x z, up = rt x fh, the driver's copy)
                        def _basis_w(fh_):
                            rt_ = torch.cross(fh_, zw.expand(N, 3), dim=-1); rt_ = rt_ / rt_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                            up_ = torch.cross(rt_, fh_, dim=-1); up_ = up_ / up_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                            return rt_, up_
                        rt_t, up_t = _basis_w(fh_w_true); rt_s, up_s = _basis_w(fh_w_stu)
                        FRAMELOG["dir_true_w"].append((dirs[:, :1] * rt_t + dirs[:, 1:] * up_t).cpu())
                        FRAMELOG["dir_student_w"].append((dirs[:, :1] * rt_s + dirs[:, 1:] * up_s).cpu())
                        FRAMELOG["src"].append(ada.last_src.to(torch.int8).cpu())
                    if args_cli.reenter_vf_hat > 0.0 and ada.last_vf_hat is not None:
                        # item 3 hysteresis: vf_hat < T held N steps, no claim window in progress, budget left
                        vfh_ = ada.last_vf_hat
                        low = exited & torch.isfinite(vfh_) & (vfh_ < args_cli.reenter_vf_hat)
                        reenter_run = torch.where(low, reenter_run + 1, torch.zeros_like(reenter_run))
                        back = exited & (reenter_run >= args_cli.reenter_hold) & (ada._claim_run == 0) & (k < args_cli.ap2_steps)
                        if bool(back.any()):
                            rid = torch.nonzero(back).flatten()
                            exited[rid] = False; reenter_run[rid] = 0; n_reenter += int(rid.numel()); reenter_steps.append(k)
                    driving = (~exited) & (k < args_cli.ap2_steps)
                    amp_vec = torch.where(driving, torch.full((N,), A, dtype=torch.float64, device=dev), torch.zeros(N, dtype=torch.float64, device=dev))
                    ph_log = torch.atan2(dirs[:, 1], dirs[:, 0]) % (2 * math.pi)
                else:
                    ph = args_cli.omega * (t - ctrl_start) * dt
                    dirs = torch.tensor([[math.cos(ph), math.sin(ph)]], dtype=torch.float64, device=dev).expand(N, 2)
                    amp_vec = torch.full((N,), amp, dtype=torch.float64, device=dev)
                    ph_log = torch.full((N,), float(ph % (2 * math.pi)), dtype=torch.float64, device=dev)
                a, info = osc.step(q_meas, p_tgt, R0, dirs, amp_vec, dt, V_MAX, null_j6=nj6, phase_log=ph_log)
                if AP2 and args_cli.post_stop_hold == "joint" and bool(exited.any()):
                    # item 3: held envs command their frozen stop configuration; the OSC state follows so its
                    # next inverse starts from the commanded pose. Its logged rdot/v are the would-be solve.
                    osc.q_cmd = torch.where(exited[:, None], q_hold, osc.q_cmd)
                    a = torch.where(exited[:, None], (q_hold - osc.c) / osc.s, a)
                if AP2 and D2 and bool(returning.any()):
                    if args_cli.d2_ramp_rad > 0.0:
                        step_ = (q_best - q_ret_cmd).clamp(-args_cli.d2_ramp_rad, args_cli.d2_ramp_rad)
                        q_ret_cmd = torch.where(returning[:, None], q_ret_cmd + step_, q_ret_cmd); q_tgt = q_ret_cmd
                    else:
                        q_tgt = q_best
                    osc.q_cmd = torch.where(returning[:, None], q_tgt, osc.q_cmd)
                    a = torch.where(returning[:, None], (q_tgt - osc.c) / osc.s, a)
                a = a.to(torch.float32)
                LOG["frac_cbf"].append(info["frac_cbf"])
                RD["cmd"].append(info["rdot_cmd"].cpu()); RD["exec"].append(info["rdot_exec"].cpu())
                RD["r_star"].append(info["r_star"].cpu())
                if AP2:
                    AP2LOG["v_cmd"].append(info["v_tan_raw"].norm(dim=-1).cpu()); AP2LOG["v_exec"].append(info["v_tan_cmd"].norm(dim=-1).cpu())
                    AP2LOG["dirs"].append(dirs.cpu()); AP2LOG["amp"].append(amp_vec.cpu()); AP2LOG["exited"].append(exited.cpu())
                    if D2:
                        AP2LOG["hold_run"].append(vfh_run.clone().cpu()); AP2LOG["verify_fire"].append(verify_fire.clone().cpu()); AP2LOG["returning"].append(returning.clone().cpu())
                    AP2LOG["rdot_cmd"].append(info["rdot_cmd"].cpu()); AP2LOG["rdot_exec"].append(info["rdot_exec"].cpu())
                    AP2LOG["r_star"].append(info["r_star"].cpu())
            if REACH:
                kk = t - ctrl_start; use_v5r = env.d2_latch_ok & (kk >= REACH_START - ctrl_start)
                obs, _, _, _, _ = env.step(reach_step_action(a.clamp(-1.0, 1.0), use_v5r).clamp(-1.0, 1.0))
                r_err = (robot.data.body_pos_w[:, ee_id] - true_target_w()).norm(dim=-1).to(torch.float64)
                within = use_v5r & (r_err < 0.03)
                reach_hold = torch.where(within, reach_hold + 1, torch.zeros_like(reach_hold))
                newly = (reached_at < 0) & (reach_hold >= 30)
                reached_at = torch.where(newly, torch.full_like(reached_at, kk), reached_at); err_at_reached = torch.where(newly, r_err, err_at_reached)
                AP2LOG["reach_err"].append(r_err.cpu()); AP2LOG["reach_active"].append(use_v5r.cpu())
            else:
                obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))
            p_cam, cos_a, th = mdp.camera_target_geometry(env, **CAM)
            op, Rm = cam_frames()
            LOG["theta"].append(torch.rad2deg(th).cpu()); LOG["in_view"].append((cos_a > COS_FOV).cpu())
            LOG["rng"].append(p_cam.norm(dim=-1).cpu()); LOG["op"].append(op.cpu())
            LOG["q"].append(robot.data.joint_pos[:, left_dof].cpu())
            # STAGE-0 item 2: commanded vs MEASURED right-arm q. The command is asserted bit-constant
            # below; the measured state is not expected to be -- a teleported arm on an implicit PD
            # settles on tau = k_d/k_p, so the first ~15 steps carry a hold transient by construction.
            LOG["q_right"].append(robot.data.joint_pos[:, right_dof].cpu())
            LOG["q_right_cmd"].append(right.processed_actions.detach().cpu())
            lpa, rpa = robot.data.body_pos_w[:, li_all], robot.data.body_pos_w[:, ri_all]
            LOG["inter_all"].append((lpa.unsqueeze(2) - rpa.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values.cpu())
            _inf = locals().get("info")
            LOG["cbf_env"].append(_inf["cbf_env"].cpu() if (src == 1 and isinstance(_inf, dict) and "cbf_env" in _inf)
                                  else torch.zeros(env.num_envs))
            # STAGE-0 item 2 investigation: does the BASE move? Both arms are one articulation on base_link;
            # a right-shoulder creep under sustained fast left-arm motion with no contact points at the root.
            LOG["root_pose"].append(torch.cat([robot.data.root_pos_w, robot.data.root_quat_w], -1).cpu())
            # and the torque the PD is applying to hold it: at steady state this IS the gravity torque, so the
            # sag magnitude can be checked as tau / k_p instead of estimated from link masses.
            LOG["tau_right"].append(robot.data.applied_torque[:, right_dof].cpu())
            LOG["vf"].append(vf_now(p_cam, op, Rm).float().cpu())
            lp, rp = robot.data.body_pos_w[:, li], robot.data.body_pos_w[:, ri]
            LOG["inter"].append((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values.cpu())
            LOG["src"].append(src); LOG["a_absmax"].append(float(a.abs().max()))
            if t >= ctrl_start and (args_cli.mode in ("sweep", "ap2") or t < rec_end):
                d = (op - op_pre).double()
                # decomposed about the TRUE ray on every run, so the realised-velocity scalars stay comparable when
                # --target-source student moves fh_w (review 2026-09-12)
                v_real.append(torch.stack([(d - (d * fh_w_true).sum(-1, keepdim=True) * fh_w_true).norm(dim=-1) / dt,
                                           (d * fh_w_true).sum(-1).abs() / dt], -1).cpu())
                if AP2:
                    last_dop = d
                    AP2LOG["dop"].append(d.cpu()); AP2LOG["p_cam"].append(p_cam.double().cpu())
                    AP2LOG["claim_run"].append(ada._claim_run.clone().cpu()); AP2LOG["latched"].append(ada.latched.clone().cpu())
            if AP2 and (args_cli.dump_envs or view is not None) and t >= DUMP_T0:
                if t == DUMP_T0:
                    v0 = (VF0 if DIRECT else LOG["vf"][-1]).numpy()
                    partial_ids = [int(n) for n in range(N) if 0.10 < v0[n] < 0.90]
                    if args_cli.dump_envs:
                        dump_set = partial_ids if args_cli.dump_envs == "partial" else [int(x) for x in args_cli.dump_envs.split(",")]
                        print(f"[dump] {len(dump_set)} envs: {dump_set}")
                    if view is not None and args_cli.viewer_env == "partial":
                        view["env"] = partial_ids[0] if partial_ids else 0
                        print(f"[viewer] PARTIAL-start envs {partial_ids} -> watching env {view['env']} (start vf {v0[view['env']]:.2f})", flush=True)
                    if view is not None:
                        view_park(view["env"])
                if dump_set is not None and (t == DUMP_T0 or (t - ctrl_start) % args_cli.dump_every == 0):
                    dump_frame(t, t - ctrl_start)
            if view is not None:
                if t % 2 == 0 or t == DUMP_T0:
                    view_update(t, t - ctrl_start)
                if view["t_wall"] is None:
                    view["t_wall"] = time.perf_counter()
                lag = view["t_wall"] + (t + 1) * dt * args_cli.viewer_slow - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
                if view["esc"] or not simulation_app.is_running():
                    print(f"[viewer] stopped at step {t} (ESC); nothing summarised", flush=True); sys.stdout.flush(); os._exit(0)
            if args_cli.mode == "handoff" and t == ret_end - 1:
                ret_done = float((robot.data.joint_pos[:, left_dof[5]].double() - J6_V5S).abs().max())
            if t % 200 == 0:
                print(f"  step {t:>5}/{total} src {src} theta med {float(th.median())*57.2958:6.2f} in_view {float((cos_a>COS_FOV).float().mean()):.3f} "
                      f"vf med {float(LOG['vf'][-1].median()):.3f}  t {time.perf_counter()-t0:5.0f}s", flush=True)

    if view is not None:
        # keep both windows up until ESC, so the end state can be looked at
        print("[viewer] rollout done -- windows stay open; ESC in the wrist window closes", flush=True)
        while not view["esc"] and simulation_app.is_running():
            simulation_app.update(); vfig.canvas.flush_events(); time.sleep(0.05)
    st = {k: torch.stack(v).numpy() for k, v in LOG.items() if k not in ("src", "frac_cbf", "a_absmax")}
    # STAGE-0 direct mode: there is no step before take-over -- the reference row for "the state at take-over"
    # is the accepted start state (what the OSC took as R0), held in START.
    def _ref_row(arr, key):
        return arr[ctrl_start - 1:ctrl_start] if ctrl_start > 0 else np.asarray(START[key], dtype=arr.dtype)[None, :]
    # ---- STAGE-0 item 2/5: is the right arm actually static?
    QR, QRC = st["q_right"], st["q_right_cmd"]                       # (T, N, 6)
    cmd_const = bool(np.all(QRC == QRC[0]))                          # BITWISE, every step vs step 0
    cmd_drift = float(np.abs(QRC - QRC[0]).max())
    meas_drift_per_env = np.abs(QR - QR[0]).max(axis=(0, 2))         # (N,) max over steps and joints
    meas_drift = float(meas_drift_per_env.max())
    #: the operator's Stage-0 bar (2026-09-09): measured hold error above this is worth investigating,
    #: below it is the simulator's hold error and is reported, not failed.
    RIGHT_DRIFT_BAR_RAD = 0.01
    right_static = {"cmd_bitwise_constant": cmd_const, "cmd_max_abs_drift_rad": cmd_drift,
                    "meas_max_abs_drift_rad": meas_drift, "bar_rad": RIGHT_DRIFT_BAR_RAD,
                    "meas_within_bar": bool(meas_drift <= RIGHT_DRIFT_BAR_RAD),
                    "meas_drift_p50_rad": float(np.median(meas_drift_per_env)),
                    "meas_drift_p90_rad": float(np.percentile(meas_drift_per_env, 90)),
                    "n_envs_over_bar": int((meas_drift_per_env > RIGHT_DRIFT_BAR_RAD).sum()),
                    "settle_excluded_steps": 0,
                    "cmd_mode": "auto" if RIGHT_CMD_AUTO else ("explicit" if RIGHT_CMD is not None else "anchor"),
                    "cmd_vector": QRC[0, 0].tolist(), "anchor": list(args_cli.right_anchor_q) if args_cli.right_anchor_q else None,
                    "calibration": RIGHT_CAL}
    print(f"[right-arm] q_cmd bitwise constant: {cmd_const} (max|d| {cmd_drift:.3e} rad) | "
          f"MEASURED max drift {meas_drift:.5f} rad over {QR.shape[0]} steps x {QR.shape[1]} envs "
          f"(p50 {np.median(meas_drift_per_env):.5f}, p90 {np.percentile(meas_drift_per_env, 90):.5f}); "
          f"bar {RIGHT_DRIFT_BAR_RAD} -> {'PASS' if meas_drift <= RIGHT_DRIFT_BAR_RAD else 'INVESTIGATE'} "
          f"({int((meas_drift_per_env > RIGHT_DRIFT_BAR_RAD).sum())} env(s) over)", flush=True)
    src = np.array(LOG["src"]); OP = st["op"]
    ctl = src == 1
    TH, IV, RG, VF, Q = st["theta"], st["in_view"], st["rng"], st["vf"], st["q"]
    sel = ctl if ctl.any() else np.ones(len(src), bool)
    rbar = RG[sel].mean(0, keepdims=True); drel = np.abs(RG[sel] - rbar) / np.maximum(rbar, 1e-9)
    vr = np.stack([x.numpy() for x in v_real]) if v_real else np.zeros((1, N, 2))
    rev = int(round(2 * math.pi / args_cli.omega / dt))
    j6 = Q[sel][..., 5]
    # the executed triple's third component, over the control steps (empty when the OSC never ran)
    rdot_report = {"K_R": args_cli.range_setpoint, "a3": args_cli.a3, "band_hi": args_cli.range_band_hi}
    if RD["cmd"]:
        rc = torch.stack(RD["cmd"]).numpy(); re_ = torch.stack(RD["exec"]).numpy(); rs = torch.stack(RD["r_star"]).numpy()
        np.savez_compressed(out / "radial.npz", rdot_cmd=rc, rdot_exec=re_, r_star=rs)     # AP-3.1 item 4
        rdot_report.update(
            r_star_over_r0_med=float(np.median(rs / np.maximum(_ref_row(RG, "range_m"), 1e-9))),
            rdot_cmd_mps_absmed=float(np.median(np.abs(rc))), rdot_exec_mps_absmed=float(np.median(np.abs(re_))),
            rdot_exec_over_cmd_med=(float(np.median(re_[np.abs(rc) > 1e-9] / rc[np.abs(rc) > 1e-9]))
                                    if args_cli.range_setpoint > 0.0 and (np.abs(rc) > 1e-9).any() else float("nan")))
    # STAGE-0 item 3: the leaf DISTRIBUTION is provenance on EVERY cell, not only ap2 ones -- a spec
    # cell and a ray cell must never be pooled, so which one this is has to be readable from the
    # file itself. (This dict is built after the rollout; adding keys cannot touch the arrays.)
    res = {"mode": args_cli.mode, "amplitude": A, "j6": args_cli.j6, "V_MAX_mps": V_MAX, "v_cmd_mps": A * V_MAX,
           "leaf_k": args_cli.leaf_k, "leaf_place": args_cli.leaf_place, "ray_band": args_cli.ray_band,
           "ray_band_lohi": None if RAY_BAND is None else list(RAY_BAND),
           "seed": args_cli.seed, "num_envs": N, "dt": dt, "settle_steps": SETTLE_STEPS, "ctrl_start": ctrl_start,
           "gains": {"kp": args_cli.kp, "kr": args_cli.kr, "rho": args_cli.rho, "lam": args_cli.lam,
                     "klim": args_cli.klim, "wmax": args_cli.wmax, "omega": args_cli.omega},
           "limits_lo": lo.cpu().numpy().tolist(), "limits_hi": hi.cpu().numpy().tolist(), "xcheck_a": xa,
           "right_static": right_static, "reset_mode": args_cli.reset_mode,
           "start_state": None if START is None else {
               "n_accepted": int(START["accepted"].sum()), "n_envs": int(N), "re_resets": int(START["tries"].sum()),
               "acceptance_per_draw": float(N / max(N + int(START["tries"].sum()), 1)), "reasons": reasons_hist,
               "band": list(RAY_BAND), "clearance_bar_m": args_cli.start_clearance_m, "range_band_m": list(args_cli.start_range_m),
               "exec_bar": args_cli.start_exec_bar, "max_tries": args_cli.reset_max_tries,
               "vf_p10_p50_p90": [float(np.percentile(START["vf"], q)) for q in (10, 50, 90)],
               "range_p10_p50_p90": [float(np.percentile(START["range_m"], q)) for q in (10, 50, 90)],
               "exec_frac_p10_p50_p90": [float(np.percentile(START["exec_frac"], q)) for q in (10, 50, 90)],
               "nearest_clear_cm_p10_p50_p90": [float(np.nanpercentile(START["nearest_clear_m"], q) * 100) for q in (10, 50, 90)],
               "nearest_clear_none_within_14cm": int(np.isnan(START["nearest_clear_m"]).sum()),
               "clearance_min_m": float(START["clearance_m"].min())},
           "in_view_frac": float(IV[sel].mean()), "tight_lt15_frac": float((TH[sel] < 15.0).mean()),
           "bearing_deg_p50": float(np.median(TH[sel])), "bearing_deg_p95": float(np.percentile(TH[sel], 95)),
           "range_drift_rel_p50": float(np.median(drel)), "range_drift_rel_p90": float(np.percentile(drel, 90)),
           "range_drift_rel_max": float(drel.max()),
           "range_barrier_frac": args_cli.range_barrier, "barrier_alpha": args_cli.barrier_alpha,
           "range_setpoint": rdot_report,
           "frac_barrier_active": (osc.n_barrier_hits / max(osc.n_barrier_steps, 1)),
           "min_range_over_r0": float((RG[sel] / np.maximum(RG[sel][0:1], 1e-9)).min()),
           "min_range_m": float(RG[sel].min()), "max_range_m": float(RG[sel].max()),
           "v_tan_realised_mps_p50": float(np.median(vr[..., 0])), "v_radial_realised_mps_p50": float(np.median(vr[..., 1])),
           "v_tan_realised_over_cmd": (float(np.median(vr[..., 0])) / (A * V_MAX) if A > 0 else float("nan")),
           "radial_share_p50": float(np.median(vr[..., 1] / np.maximum(np.linalg.norm(vr, axis=-1), 1e-12))),
           "frac_cbf_steps": float(np.mean(LOG["frac_cbf"])) if LOG["frac_cbf"] else 0.0,
           "cbf_per_joint": (osc.cbf_per_joint / max(len(LOG["frac_cbf"]), 1)).cpu().numpy().tolist(),
           "action_absmax": float(max(LOG["a_absmax"])),
           "j6_rms_rad": float(np.sqrt((j6 ** 2).mean())), "j6_min": float(j6.min()), "j6_max": float(j6.max()),
           "j6_range_per_env_med": float(np.median(j6.max(0) - j6.min(0))),
           "j6_frac_at_limit": float(((j6 <= float(lo[5]) + 1e-3) | (j6 >= float(hi[5]) - 1e-3)).mean()),
           "vf_mean": float(VF[sel].mean()),
           "vf_regime_frac": {"CLEAR": float((VF[sel] >= 0.90).mean()), "PARTIAL": float(((VF[sel] > 0.10) & (VF[sel] < 0.90)).mean()),
                              "HIDDEN": float((VF[sel] <= 0.10).mean())},
           "inter_arm_min_m": float(st["inter"][sel].min()), "inter_arm_med_m": float(np.median(st["inter"][sel])),
           "vf_window_max_px": C.MAXWIN["S"], "target_z_min_m": C.MAXWIN["zmin"],
           "wall_clock_s": time.perf_counter() - t0}
    if ctl.any():
        i0 = int(np.nonzero(ctl)[0][0])
        vf0 = VF[i0]; part0 = (vf0 > 0.10) & (vf0 < 0.90)
        hz = VF[i0:i0 + rev]
        res.update(n_partial_start=int(part0.sum()), frac_partial_start=float(part0.mean()),
                   frac_partial_start_reaching_CLEAR_in_1rev=float((hz >= 0.90).any(0)[part0].mean()) if part0.any() else float("nan"),
                   revolution_steps=rev)
        dvf = np.diff(VF[sel], axis=0) / dt
        pn = (VF[sel][:-1] > 0.10) & (VF[sel][:-1] < 0.90)
        res.update(dvf_dt_abs_med_partial=float(np.median(np.abs(dvf[pn]))) if pn.any() else float("nan"),
                   dvf_dt_abs_p90_partial=float(np.percentile(np.abs(dvf[pn]), 90)) if pn.any() else float("nan"))
    if args_cli.mode == "latch" and ada is not None:
        arr = ada.arrays()
        lat = arr["latched"]                                   # (T, N) bool, from the take-over reset
        step_of = np.where(lat.any(0), lat.argmax(0), -1)
        got = step_of[step_of >= 0]
        tw = (env.command_manager.get_command(CAM["command_name"])[:, :3]).double().cpu().numpy()
        lp = ada.latched_point_root.double().cpu().numpy()
        err_mm = np.linalg.norm(lp - tw, axis=-1) * 1000.0
        ok = step_of >= 0
        res.update(latch={
            "controller": args_cli.controller, "student_spec": args_cli.student_spec,
            "converge_steps": args_cli.latch_converge_steps, "window": args_cli.latch_window,
            "n_latched": int(ok.sum()), "n_envs": int(N), "frac_latched": float(ok.mean()),
            "frac_latched_within_40": float((ok & (step_of < 40)).mean()),
            "latch_step_med": float(np.median(got)) if got.size else float("nan"),
            "latch_step_p90": float(np.percentile(got, 90)) if got.size else float("nan"),
            "latch_step_max": float(got.max()) if got.size else float("nan"),
            "latch_err_mm_med": float(np.median(err_mm[ok])) if ok.any() else float("nan"),
            "latch_err_mm_p95": float(np.percentile(err_mm[ok], 95)) if ok.any() else float("nan"),
            "latch_err_mm_max": float(err_mm[ok].max()) if ok.any() else float("nan"),
            "claim_frac": float(arr["claim"].mean()), "c_hat_med": float(np.median(arr["c_hat"])),
            "theta_med_deg_at_takeover": float(np.median(TH[ctrl_start])),
        })
        np.savez_compressed(out / "latch.npz", **{k: v for k, v in arr.items()
                                                  if k in ("latched", "claim", "c_hat", "win_stable", "p_est_root", "border_px", "fk_clear")},
                            latched_point_root=lp, target_root=tw, latch_step=step_of, err_mm=err_mm)
        print(f"  LATCH [{args_cli.controller}] {int(ok.sum())}/{N} latched, {float((ok & (step_of<40)).mean()):.3f} within 40 steps; "
              f"step med {res['latch']['latch_step_med']:.1f} p90 {res['latch']['latch_step_p90']:.1f}; "
              f"error med {res['latch']['latch_err_mm_med']:.2f} mm p95 {res['latch']['latch_err_mm_p95']:.2f} mm")
    if args_cli.mode == "handoff":
        ret = src == 2; post = np.zeros(len(src), bool); post[ret_end:] = True
        j6a = Q[..., 5]
        tgt_ok = np.abs(j6a - J6_V5S) < 0.01
        steps_ret = []
        for n in range(N):
            w = np.nonzero(tgt_ok[rec_end:ret_end, n])[0]
            steps_ret.append(w[0] if len(w) else np.nan)
        steps_ret = np.array(steps_ret, dtype=float)
        th_ret = TH[rec_end:ret_end]
        th_post = TH[ret_end:]
        res.update(handoff={
            "recover_start": ctrl_start, "recover_end": rec_end, "return_end": ret_end,
            "j6_return_steps_med": float(np.nanmedian(steps_ret)), "j6_return_steps_p90": float(np.nanpercentile(steps_ret, 90)),
            "j6_return_frac_converged": float(np.isfinite(steps_ret).mean()),
            "j6_residual_max_rad": ret_done,
            "pointing_disturbance_deg_med_during_return": float(np.median(th_ret)),
            "pointing_disturbance_deg_p95_during_return": float(np.percentile(th_ret, 95)),
            "pointing_deg_at_handback": float(np.median(TH[ret_end])) if ret_end < len(TH) else float("nan"),
            "tight_next30": float((th_post[:30] < 15.0).mean()) if len(th_post) >= 30 else float("nan"),
            "tight_next100": float((th_post[:100] < 15.0).mean()) if len(th_post) >= 100 else float("nan"),
            "frac_envs_recovered_in_30": float(((th_post[:30] < 15.0).any(0)).mean()) if len(th_post) >= 30 else float("nan"),
            "frac_envs_tight_at_30": float((th_post[29] < 15.0).mean()) if len(th_post) > 29 else float("nan"),
            "tight_steady_state_ref": float((TH[SETTLE_STEPS:ctrl_start] < 15.0).mean()) if ctrl_start > SETTLE_STEPS else float("nan"),
        })
    if AP2:
        L2 = {k: torch.stack(v).numpy() for k, v in AP2LOG.items() if v}
        Tc = L2["dop"].shape[0]
        ex = exit_step.cpu().numpy(); sv = start_vf.cpu().numpy()
        part = (sv > 0.10) & (sv < 0.90); hid = sv <= 0.10; clr = sv >= 0.90
        S = args_cli.ap2_horizon; SD = args_cli.ap2_steps                         # scored at the horizon; driven to SD
        drv_mask = L2["amp"] > 0.0                                                # (Tc,N) driving steps
        in_hz = np.arange(Tc)[:, None] < S
        succ = part & (ex >= 1) & (ex <= S)
        succ_full = part & (ex >= 1) & (ex <= SD)
        # the STOP against the TRUTH: with --stop-rule true_vf these are the same array
        tex = true_exit_step.cpu().numpy()
        succ_true = part & (tex >= 1) & (tex <= S)
        vf_at_stop = np.array([VF[ctrl_start + int(ex[n]), n] if 0 <= ex[n] < Tc else np.nan for n in range(N)])
        step_len = np.linalg.norm(L2["dop"], axis=-1)                             # (Tc,N)
        # camera path until the exit (exit at k = the state after control step k-1), or over the whole drive if none
        path = np.array([step_len[:int(ex[n]) if 0 <= ex[n] <= S else S, n].sum() for n in range(N)])
        path_drive = (step_len * drv_mask).sum(0)                                 # over all driving steps
        ratio = np.where(drv_mask, L2["v_exec"] / np.maximum(L2["v_cmd"], 1e-15), np.nan)
        ratio_env = np.nanmean(ratio, axis=0) if drv_mask.any() else np.full(N, np.nan)
        # the deployment detector on the driver's trajectory: claim run-length >= exit_claims while driving, before the true exit
        det = (L2["claim_run"] >= args_cli.exit_claims) & drv_mask & in_hz
        fe_step = np.where(det.any(0), det.argmax(0), -1)
        false_exit = part & (fe_step >= 0)
        vf_at_fe = np.array([VF[ctrl_start + fe_step[n], n] if fe_step[n] >= 0 else np.nan for n in range(N)])
        # the student's error where the detector fired, and the error the (l) latch WOULD have taken there
        # (mean of the next 10 estimated points vs the true target, root frame; the arm keeps driving in this
        # harness where the deployment would stop, so the window is under motion -- pessimistic, if anything)
        arr = ada.arrays()
        keep = ("point_err_mm", "r_hat", "r_true", "c_hat", "claim", "p_est_root", "p_cam_true", "latched", "win_stable",
                "border_px", "fk_clear", "src",
                # STAGE-0 item 7: the bearing and range ACTUALLY FED, so RL_AP_OBS_SPEC_V0 can be
                # assembled from a cell without reconstructing the BRIDGE/PRIOR rows (p_est_root is
                # the raw student point and is NOT what was fed on those rows).
                "b_fed", "r_fed",
                # STEP52 (b)+(g): the stop signal's two counts, the occluder-direction histogram, and the
                # camera pose + keypoint the offline validation needs
                "n_red", "n_fp_hat", "vf_hat", "occ_sector", "occ_n", "uv", "opt_pos_root", "opt_quat_w", "point_cam",
                # AP-3.1 item 2: the tracked denominator's own quantities (absent when the spec is untracked)
                "n_fp_tracked", "r_fk", "entry_src", "entry_r")
        al = {k: arr[k] for k in keep if k in arr}
        ok_len = al["claim"].shape[0] == Tc; ok_lat = ok_len and np.array_equal(al["latched"], L2["latched"])
        print(f"[adapter] arrays {al['claim'].shape} vs the ap2 log ({Tc}, {N}): length {'PASS' if ok_len else 'FAIL'}, "
              f"latched identical {'PASS' if ok_lat else 'FAIL'}")
        tw_root = env.command_manager.get_command(CAM["command_name"])[:, :3].double().cpu().numpy()
        pe_fe = np.full(N, np.nan); wl_fe = np.full(N, np.nan)
        if ok_len:
            for n in range(N):
                if fe_step[n] >= 0:
                    j = int(fe_step[n]); pe_fe[n] = al["point_err_mm"][j, n]
                    wl_fe[n] = np.linalg.norm(al["p_est_root"][j:j + 10, n].mean(0) - tw_root[n]) * 1000.0
        # latch within ap2_post steps AFTER the true exit (the latch clock was reset at the exit)
        lat = L2["latched"]
        latch_delay = np.full(N, np.nan)
        for n in range(N):
            if ex[n] >= 0:
                w = lat[int(ex[n]):int(ex[n]) + args_cli.ap2_post, n]
                if w.any():
                    latch_delay[n] = int(w.argmax())
        lae = np.isfinite(latch_delay)
        # (o) co-primaries on the PARTIAL-start envs over their driving steps
        pc = L2["p_cam"]; zc = pc[..., 2]
        u = pc[..., 0] / np.where(np.abs(zc) < 1e-9, 1e-9, zc) * C.CAM1[0] + C.CAM1[2]
        v = pc[..., 1] / np.where(np.abs(zc) < 1e-9, 1e-9, zc) * C.CAM1[1] + C.CAM1[3]
        live = (zc > 0) & (np.minimum(np.minimum(u, C.W_IMG - u), np.minimum(v, C.H_IMG - v)) >= 20.0)
        dm_p = drv_mask[:, part]
        r_c = RG[ctrl_start:ctrl_start + Tc]; r0 = _ref_row(RG, "range_m")
        band_ok = ((r_c / np.maximum(r0, 1e-9) >= 0.90) & (r_c / np.maximum(r0, 1e-9) <= 1.10)).all(0)
        g = lambda x: float(np.median(x)) if np.size(x) else float("nan")
        p90 = lambda x: float(np.percentile(x, 90)) if np.size(x) else float("nan")
        res["ap2"] = {
            "driver": args_cli.driver, "exit_vf": args_cli.exit_vf, "exit_claims": args_cli.exit_claims, "drive_steps": SD,
            "stop_rule": args_cli.stop_rule, "stop_vf_hat": args_cli.stop_vf_hat, "stop_hold": args_cli.stop_hold,
            "post_stop_hold": args_cli.post_stop_hold, "reenter_vf_hat": args_cli.reenter_vf_hat, "stop_gate": args_cli.stop_gate, "stop_vf_hat_max": args_cli.stop_vf_hat_max,
            "reenter_hold": args_cli.reenter_hold, "n_reenter": int(n_reenter), "reenter_steps": reenter_steps,
            "success_true_within_horizon": float(succ_true.sum() / max(part.sum(), 1)), "n_success_true": int(succ_true.sum()),
            "stop_at_true_clear_frac": float((vf_at_stop[succ] >= args_cli.exit_vf).mean()) if succ.any() else float("nan"),
            "vf_at_stop_med": g(vf_at_stop[succ]), "vf_at_stop_p10": (float(np.percentile(vf_at_stop[succ], 10)) if succ.any() else float("nan")),
            "horizon": S, "post_steps": args_cli.ap2_post, "leaf_k": args_cli.leaf_k, "leaf_place": args_cli.leaf_place, "ray_band": args_cli.ray_band,
            "ray_band_lohi": None if RAY_BAND is None else list(RAY_BAND), "wall_aware": bool(args_cli.wall_aware),
            "n_partial_start": int(part.sum()), "n_hidden_start": int(hid.sum()), "n_clear_start": int(clr.sum()),
            "success_within_drive": float(succ.sum() / max(part.sum(), 1)), "n_success": int(succ.sum()),
            "success_within_full_drive": float(succ_full.sum() / max(part.sum(), 1)), "n_success_full": int(succ_full.sum()),
            "t_exit_steps_med": g(ex[succ]), "t_exit_steps_p90": p90(ex[succ]),
            "n_exit_after_drive": int((part & (ex > S)).sum()), "n_never": int((part & (ex < 0)).sum()),
            "point_err_at_false_exit_mm_med": g(pe_fe[false_exit]), "point_err_at_false_exit_mm_p90": p90(pe_fe[false_exit]),
            "wouldbe_latch_err_mm_med": g(wl_fe[false_exit]), "wouldbe_latch_err_mm_p90": p90(wl_fe[false_exit]),
            "wouldbe_latch_gt20mm_frac": float((wl_fe[false_exit] > 20.0).mean()) if false_exit.any() else float("nan"),
            "adapter_aligned": bool(ok_lat),
            "path_to_exit_m_med": g(path[succ]), "path_drive_m_med": g(path_drive[part]),
            "exec_over_cmd_med": g(ratio_env[part]), "exec_over_cmd_p10": float(np.nanpercentile(ratio_env[part], 10)) if part.any() else float("nan"),
            "false_exit_frac": float(false_exit.sum() / max(part.sum(), 1)), "n_false_exit": int(false_exit.sum()),
            "false_exit_step_med": g(fe_step[false_exit]), "false_exit_vf_med": g(vf_at_fe[false_exit]),
            "false_exit_before_success_frac": float((false_exit & succ & (fe_step < ex)).sum() / max(succ.sum(), 1)),
            "latch_after_exit_frac": float((lae & succ).sum() / max(succ.sum(), 1)), "latch_delay_med": g(latch_delay[lae & succ]),
            "latch_delay_p90": p90(latch_delay[lae & succ]),
            "clear_start_latch_frac": float((lae & clr).sum() / max(clr.sum(), 1)), "clear_start_latch_delay_med": g(latch_delay[lae & clr]),
            "hidden_start_exit_frac": float(((ex >= 1) & (ex <= S) & hid).sum() / max(hid.sum(), 1)),
            "vf_end_of_drive_med_partial_fail": g(VF[ctrl_start + S - 1][part & ~succ]),
            "in_view_partial_drive": float(IV[ctrl_start:ctrl_start + Tc][:, part][dm_p].mean()) if dm_p.any() else float("nan"),
            "live_partial_drive": float(live[:, part][dm_p].mean()) if dm_p.any() else float("nan"),
            "band_envs_partial": int(band_ok[part].sum()), "min_r_over_r0": float((r_c / np.maximum(r0, 1e-9)).min()),
            "max_r_over_r0": float((r_c / np.maximum(r0, 1e-9)).max()),
            "inter_arm_min_partial": float(st["inter"][ctrl_start:ctrl_start + Tc][:, part].min()) if part.any() else float("nan"),
            "turns_per_env_med": g(drv.n_turn.cpu().numpy()[part]), "oracle_replans": int(drv.n_replan),
        }
        if REACH:
            L2.update(reach_latched=env.d2_latch_ok.cpu().numpy(), reach_latch_k=latch_k.cpu().numpy(), reach_latch_est_root=latch_est_root.cpu().numpy(),
                      reach_reached_at=reached_at.cpu().numpy(), reach_err_at_reached=err_at_reached.cpu().numpy(), reach_start_k=np.array(REACH_START - ctrl_start),
                      reach_steps=np.array(args_cli.d2_reach_steps), reach_ckpt=np.array(args_cli.d2_reach))
        if D2:
            L2.update(d2_q_best=q_best.cpu().numpy(), d2_best_k=best_k.cpu().numpy(), d2_best_c_hat=best_c.cpu().numpy(), d2_best_fallback=best_fallback.cpu().numpy(),
                      d2_return_reached=return_reached.cpu().numpy(), d2_verify_fire_k=verify_fire_k.cpu().numpy(), d2_store_excluded=store_excluded.cpu().numpy(),
                      d2_schedule=np.array([args_cli.ap2_steps, D2_RET, D2_SET, D2_VER]), d2_arm=np.array(args_cli.best_return))
        np.savez_compressed(out / "ap2.npz", **L2, exit_step=ex, start_vf=sv, vf=VF, path_to_exit=path, ratio_env=ratio_env,
                            true_exit_step=true_exit_step.cpu().numpy(), stop_rule=np.array(args_cli.stop_rule),
                            false_exit_step=fe_step, vf_at_false_exit=vf_at_fe, latch_delay=latch_delay, live=live,
                            band_ok=band_ok, n_turn=drv.n_turn.cpu().numpy(), ctrl_start=np.array(ctrl_start), dt=np.array(dt),
                            point_err_at_false_exit=pe_fe, wouldbe_latch_err=wl_fe, target_root=tw_root,
                            horizon=np.array(S), drive_steps=np.array(SD),
                            **({"phi_random": drv.phi_tab.cpu().numpy()} if getattr(drv, "phi_tab", None) is not None else {}))
        if OBSV1 is not None:
            # o_T: the terminal observation (adapter state after the last env.step, last action) so obs_v1 X has T+1 rows
            # o_0..o_T and online X[1:] == assemble_from_cell(cell) (which is o_1..o_T from the same arrays).
            OBSV1_X.append(OBSV1.step(ada.last_b_out, ada.last_r_out, ada.last_c_hat, ada.last_claim, ada.last_vf_hat,
                                      ada._claim_run, ada.latched, ada.last_src, AP2LOG["dirs"][-1], AP2LOG["v_cmd"][-1], AP2LOG["v_exec"][-1]))
            OBSV1_RUN.append(OBSV1.stop_run.copy())
            np.savez_compressed(out / "obs_v1.npz", X=np.stack(OBSV1_X, 0), stop_run=np.stack(OBSV1_RUN, 0),
                                spec=np.array(OBSV1_SPEC.SPEC_VERSION), obs_dim=np.array(OBSV1_SPEC.OBS_DIM),
                                stop_run_mismatch=np.array(OBSV1_MISMATCH), stop_run_checked=np.array(OBSV1_CHECKED))
            print(f"[obs_v1] {len(OBSV1_X)} rows (o_0..o_T) x {N} envs x {OBSV1_SPEC.OBS_DIM}; stop_run vs (p) hold counter: "
                  f"{'mismatches ' + str(OBSV1_MISMATCH) if OBSV1_CHECKED else 'NOT CHECKED (stop flags differ from the frozen constants)'}")
        if FRAMELOG is not None:
            np.savez_compressed(out / "frame.npz", **{k: torch.stack(v).numpy() for k, v in FRAMELOG.items()},
                                target_source=np.array(args_cli.target_source))
        np.savez_compressed(out / "adapter.npz", **al)
        if dumped:
            sheets()
        r2 = res["ap2"]
        print(f"  AP2 [{args_cli.driver}] PARTIAL-start {r2['n_partial_start']} (HIDDEN {r2['n_hidden_start']}, CLEAR {r2['n_clear_start']}): "
              f"stop[{args_cli.stop_rule}] {r2['success_within_drive']:.3f} ({r2['n_success']}) of which truly CLEAR "
              f"{r2['stop_at_true_clear_frac']:.2f}; TRUE success {r2['success_true_within_horizon']:.3f}, "
              f"t_exit med {r2['t_exit_steps_med']:.0f} p90 {r2['t_exit_steps_p90']:.0f}, "
              f"path med {r2['path_to_exit_m_med']*1000:.1f} mm, exec/cmd med {r2['exec_over_cmd_med']:.3f}, "
              f"false exits {r2['false_exit_frac']:.3f} (would-be latch err med {r2['wouldbe_latch_err_mm_med']:.1f} mm, >20 mm {r2['wouldbe_latch_gt20mm_frac']:.2f}), "
              f"latch after exit {r2['latch_after_exit_frac']:.3f} (delay med {r2['latch_delay_med']:.0f}), "
              f"LIVE {r2['live_partial_drive']:.3f}, band {r2['band_envs_partial']}/{r2['n_partial_start']}; success at {SD}: {r2['success_within_full_drive']:.3f}")
    if args_cli.wall_aware and osc.wall["v_cmd"]:
        np.savez_compressed(out / "wall_exec.npz", **{k: torch.stack(v).numpy() for k, v in osc.wall.items() if v},
                            ctrl_start=np.array(ctrl_start), dt=np.array(dt), omega=np.array(args_cli.omega),
                            limits_lo=lo.cpu().numpy(), limits_hi=hi.cpu().numpy(), wall_margin=np.array(args_cli.wall_margin))
        rr = torch.stack(osc.wall["ratio"]).numpy(); de = torch.stack(osc.wall["dir_err_deg"]).numpy()
        nw = torch.stack(osc.wall["n_walls"]).numpy(); wj = torch.stack(osc.wall["wall_joint"]).numpy()
        if AP2:                                                    # only the env-steps that commanded a velocity
            m = torch.stack(osc.wall["v_cmd"]).numpy() > 0.0
            rr = rr[m]; de = de[m]; nw = nw[m]; wj = wj[m]
            wj_mean = wj.mean(0).tolist()
        else:
            wj_mean = wj.mean((0, 1)).tolist()
        res["wall_exec"] = {"exec_over_cmd_mean": float(rr.mean()), "exec_over_cmd_p05": float(np.percentile(rr, 5)),
                            "frac_fully_blocked": float((rr < 0.01).mean()), "frac_unimpeded": float((rr > 0.99).mean()),
                            "dir_err_deg_med": float(np.median(de)), "dir_err_deg_p95": float(np.percentile(de, 95)),
                            "walls_per_step_mean": float(nw.mean()), "wall_per_joint": wj_mean}
        print(f"  WALL exec/cmd mean {rr.mean():.3f} p05 {np.percentile(rr,5):.3f}; blocked {float((rr<0.01).mean()):.3f}; "
              f"dir err med {np.median(de):.2f} deg; walls/step {nw.mean():.2f}")
    if args_cli.barrier_diag and osc.diag["intended"]:
        np.savez_compressed(out / "barrier_diag.npz",
                            **{k: torch.stack(v).numpy() for k, v in osc.diag.items() if v},
                            limits_lo=lo.cpu().numpy(), limits_hi=hi.cpu().numpy(),
                            ctrl_start=np.array(ctrl_start), dt=np.array(dt))
        print(f"  wrote barrier_diag.npz  {len(osc.diag['intended'])} control steps")
    (out / "ap1_osc.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(out / "per_env.npz", theta_deg=TH, in_view=IV, range_m=RG, opt_pos=OP, q_left=Q,
                        vf=VF, src=src, v_real=vr, limits_lo=lo.cpu().numpy(), limits_hi=hi.cpu().numpy(),
                        amplitude=np.array(A), seed=np.array(args_cli.seed), dt=np.array(dt),
                        ctrl_start=np.array(ctrl_start), settle_steps=np.array(SETTLE_STEPS),
                        q_right=QR, q_right_cmd=QRC, inter_arm_min=st["inter"], root_pose=st["root_pose"], tau_right=st["tau_right"],
                        inter_all_min=st["inter_all"], cbf_env=st["cbf_env"])
    if START is not None:
        np.savez_compressed(out / "start_state.npz", **START)
    for k in ("in_view_frac", "tight_lt15_frac", "range_drift_rel_p90", "v_tan_realised_over_cmd", "radial_share_p50",
              "frac_cbf_steps", "j6_range_per_env_med", "vf_mean", "frac_partial_start_reaching_CLEAR_in_1rev"):
        if k in res:
            print(f"  {k:<44} {res[k]}")
    print(f"  wrote {out}  {res['wall_clock_s']:.0f} s")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except BaseException:  # noqa: BLE001  -- SystemExit included: an ABORT must reach os._exit, or Isaac hangs on shutdown (STEP51)
        import traceback; traceback.print_exc(); rc = 1
    sys.stdout.flush(); os._exit(rc)
