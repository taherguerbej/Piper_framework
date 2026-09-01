# STAGE 3 — `v5-S`, the searcher: **BUILD PAUSED MID-WAY, clean stop**

Paused at the user's request, 2026-08-26, before any training run. Two source files are
on disk and complete; nothing is half-edited; nothing is committed. Resuming needs no
repair work, only the remaining files.

## 0. The brief, compressed

Train the LEFT arm to keep the target in the camera's view, on the same architecture as
`v5-R`: D1 normalised action space, D2 bridge plant, PPO from scratch, no teacher to
clone. Right arm driven exogenously with randomised reach targets from day one.

**THE ONE PRE-REGISTERED GATE.** Fraction of time the target is trackable (in-view per the
existing 55 deg cone definition) under RANDOMISED right-arm motion, divided by the same
fraction with the right arm STATIC. **Bar: >= 0.95.** This is the inverted P0.2 gate — the
decoupling must hold in both directions.

Report time-in-view, action magnitude and inter-arm min distance as basic sanity. Do NOT
build a 9-metric table; do NOT pre-emptively tune posture; do NOT touch v5-R, D1, D2 or
`contract/` except to import.

## 1. What is BUILT (on disk, uncommitted)

### `src/isaac_so_arm101/training/mdp/dual_piper_right_exogenous_action.py`

`ExogenousRightArmAction` / `Cfg`. The mirror image of `dual_piper_left_exogenous_action.py`.
`action_dim = 0`, so `total_action_dim` stays at the searcher's 6 and declaration order in
`ActionsCfg` fixes the action vector to the LEFT arm alone.

The disturbance is deliberately NOT the P0.2 source bank. It is randomised **reach
targets**: per episode draw a posture anchor and teleport to it; every `resample_steps`
(360 = 12 s, v5-R's own `right_ee_pose` cadence) draw a NEW target posture; every policy
step slew the command toward it at 0.005 rad/step = the 0.15 rad/s deployment clamp.

Two evaluation seams, both needed by the gate:
* `set_motion(False)` freezes the target at the anchor — the gate's DENOMINATOR. Posture
  randomisation stays on, so the ratio isolates motion from posture (`eval_v5r.py::_static`
  draws the same distinction).
* `reseed(seed)` restarts the anchor/target stream so the two conditions draw the SAME
  postures, making the gate a PAIRED comparison rather than merely equal in distribution.

**The anchor pool is `sample_ground_clear_anchors` reused verbatim from the left-arm term.**
Verified against `dual_piper.urdf`: the six `origin xyz/rpy` + `axis` + `limit` triples are
identical between the left and right chains, and the base joints differ only by `y = +-0.15`
(same height). Ground clearance is therefore the same function of `q` for both arms.
Re-deriving it would be a second copy of the same numbers.

It does NOT screen inter-arm clearance — an anchor can spawn the arms overlapping, and no
policy can act on that. Metrics must read `min_inter_arm_after_1s`.

### `src/isaac_so_arm101/training/mdp/dual_piper_v5s_obs.py`

Actor 23-D / critic 29-D:

```
ACTOR                          CRITIC (policy + critic)
  1 left_q_norm        (6)       + right_q_norm (6)
  2 left_qdot_norm     (6)
  3 left_last_action   (6)
  4 target_bearing_cam (3)
  5 target_range_norm  (1)
  6 inter_arm_min_distance (1)
```

`camera_target_geometry()` is the ONLY place the camera-to-target vector is computed. The
observation, all shaping rewards and the in-view metric read it, so the reward and the gate
cannot disagree about where the camera points. It is provably the same `cos_angle` as
`left_camera_pointing_cone` / the visibility flag:

```
p_cam    = R_optical^T (p_target_w - p_optical_w)
p_cam[2] = e_z . R^T d = (R e_z) . d = forward_w . d
```

so `p_cam[2] / ||p_cam||` IS that function's `cos_angle`, computed once instead of twice.

## 2. What REMAINS, in order

1. `training/mdp/dual_piper_v5s_rewards.py` — `camera_align_coarse`, `camera_align_fine`,
   importing `camera_target_geometry`. **Add the rectangular-frustum in-view line to
   `v5s_diagnostics` (section 4).**
2. `training/dual_piper_v5s_env_cfg.py` — the env cfg (section 3).
3. `training/mdp/__init__.py` — add the two (soon three) new module imports.
4. `training/__init__.py` — register `Isaac-Dual-Piper-Search-v5S` + `-Play-v5S`.
5. `training/agents/rsl_rl_ppo_cfg.py` — `DualPiperV5SPPORunnerCfg`
   (`experiment_name = "dual_piper_search_v5s"`, otherwise v5-R's optimiser verbatim).
6. Smoke: `--max_iterations 2 --num_envs 64`, confirm obs dims 23/29 and that
   `cos_angle` from `camera_target_geometry` matches `left_camera_pointing_cone`'s.
7. Full train: 4096 envs, 1500 iterations, ONE seed. The v5-R j5clip run took ~45 min
   (17:04 -> 17:49) on this RTX 5070 Laptop, so budget similar.
8. `scripts/rsl_rl/eval_v5s.py` — paired moving-vs-static rollouts, the headline ratio,
   plus in-view fraction, bearing error, RMS |a|, `min_inter_arm_after_1s`.

**Runtime is `/mnt/data/isaac_so_arm101/.venv/bin/python -u`** (3.11, isaaclab). NOT
`gui/.venv` (3.10, Gradio + ROS 2, no isaaclab) and not conda.

## 3. Env cfg, as decided

| element | value | source |
|---|---|---|
| action | 6-D D1 normalised, `left_joint.*`, `integrate_from="command"`, `clip_action=1.0` | brief says 6 joints |
| plant | D2 bridge, unchanged, arm-agnostic already | |
| target | v5-R's `right_ee_pose` command box, resample 12 s, orange sphere | reuse, comparability |
| episode | 36 s / decimation 2 / sim dt 1/60 = 30 Hz, 1080 steps | v5-R parity |
| left reset | `reset_joints_by_scale(0.5, 1.5)` | mirrors how v5-R resets its TRAINED arm |
| `velocity_limit_sim` | **left -> 0.15, right LEFT AT 1.5** | roles swap vs v5-R; clamping the exogenous arm made j4 creep 1.58 rad through its HARD limit |
| PPO | v5-R's `DualPiperV5RPPORunnerCfg` verbatim: 24 steps/env, gamma 0.99, entropy 0.005, lr 5e-4 adaptive, MLP [256,128] ELU, `clip_actions=1.0` | brief: same hyperparameters |
| rendering | none — parametric contract only | lets it run at 4096 envs |

Rewards:

| term | weight | note |
|---|---|---|
| `camera_align_coarse` = `1 - theta/pi` | **+1.0** | **the one deliberate deviation — see section 5** |
| `camera_align_fine` = `1 - tanh(theta/0.15)` | +2.0 | mirrors the reach funnel's two-scale structure |
| `left_camera_pointing_cone` (reused as-is) | +1.0 | the existing in-view ramp; total funnel 4.0/s vs v5-R's 4.9/s, so v5-R's regularisation weights transfer at a comparable relative price |
| `inter_arm_collision_penalty` | -10.0, **threshold 0.12** | spec section 6.4: at 0.05 m between link ORIGINS the links already interpenetrate, and the searcher sweeps 0.1-0.5 m/rad of camera translation through the shared workspace |
| `action_l2` / `action_rate_l2` | -0.01 / -0.01 | v5-R STARTING weights, not re-derived |
| `command_lead` | -1.0, hinge 0.10 rad | v5-R standard parity. Does NOT slow the searcher: the bridge saturates at 0.03 rad, so lead past the hinge buys no speed |

No j5 clip on the left arm (unmeasured there; brief forbids pre-emptive posture tuning).
Log the pinned fraction so it stays visible.

## 4. THE CAMERA FINDING — cone vs frustum

The training visibility definition is a **circular 55 deg cone**. The real ZED is a
**rectangle**. From the published `camera_info` at 480x270 (`fx = fy = 183.23`,
`cx = 240.9`, `cy = 139.4`):

| | training cone | real ZED | if physics-implied `fx = 193.8` |
|---|---|---|---|
| horizontal half-FOV | 55.0 deg | **52.7 deg** | 51.2 deg |
| **vertical half-FOV** | 55.0 deg | **37.3 deg** | 35.7 deg |
| corner (diagonal) | 55.0 deg | 56.6 deg | — |

**Only 75% of the solid angle inside the 55 deg cone is actually inside the real frustum**
(Monte Carlo, 200k samples). A target 45 deg off-axis vertically counts as tracked by our
gate and is off the bottom of the real image.

**DECISION: keep the 55 deg cone as the headline gate, and log the rectangular in-view
fraction beside it as ONE extra number.** Reasons: the gate is pre-registered and moving it
is the goalpost-shifting the brief warns against; `half_fov_deg = 55.0` is pinned by
`contract/tests/test_stage0_contract.py`, which asserts the two sites agree; and the two
terms that do the actual learning are functions of `theta` alone — they drive the target to
the image CENTRE, which is inside every candidate frustum. If the policy centres properly
both numbers sit near 1.0 and the discrepancy is moot; if they diverge we have learned it
for two lines of code. The rectangle is computed straight from `p_cam` in the optical frame
(`|atan2(x,z)| <= 52.7` and `|atan2(y,z)| <= 37.3`), so it needs no assumption about mount roll.

NOT switching the reward to the rectangle: it is a discontinuous indicator, spec section 6.4
ties it to the P0.6 labeller, and it would be a second unforced deviation.

The `fx` 5.8% defect is a RANGE error, not a bearing error. It touches only
`target_range_norm`'s scale and is irrelevant to pointing.

## 5. Deviations from the brief, and why

**One, and it is load-bearing.** The brief said to reuse v3's pointing-reward math. I checked
it, as instructed. `left_camera_pointing_cone` is
`(cos theta - cos 55 deg).clamp(min=0) / (1 - cos 55 deg)` — **exactly zero, with exactly zero
gradient, everywhere outside the cone.** Spec sections 6.4 and 6.6 identify that as the
specific reason a rate-limited searcher cannot learn at all: undirected exploration covers
`sqrt(n) * 0.005` rad, ~10 deg over a 45 s episode, against bearing corrections up to ~100 deg.
So `align_coarse = 1 - theta/pi` (constant gradient `1/pi` everywhere, including near pi) is
the primary term, with the cone term RETAINED as the in-view ramp. Not a refinement — it is
what makes the problem learnable.

`1 - theta/pi` rather than `0.5(1 + cos theta)`: the cosine form's gradient `-sin(theta)/2`
vanishes at BOTH `theta = 0` and `theta = pi`, putting a near-flat region exactly where the
hardest episodes start.

**Deliberately NOT taken from spec section 6, despite it being pre-registered there:** the 5-D
action space (brief says 6 joints; going 6 costs zero new code — but note section 6.3 measured
`left_joint6` at 0.02 deg/rad of bearing authority, i.e. a true null DOF and a zero-cost
attractor, so log `|a_j6|`); `gamma = 0.995`; `entropy_coef = 0.01`; the 45 s episode; the
curriculum on initial bearing error; the `mem_bearing` track-after-loss feature; the
`target_standoff` term; the acquisition bonus. The brief asked for v5-R's hyperparameters and
one gate, and the reward here is dense at every step so credit assignment is local.

## 6. Why hand-eye does NOT gate this stage

`scripts/hw/collect_handeye.py` has still never been run, and `T_link6_cam` is unmeasured on
the physical rig. That is not a blocker here, for a structural reason worth keeping:

**the searcher's target input is a camera-frame BEARING, not a world-frame position.** At
deployment that bearing comes from the real camera, so a policy that learned "drive bearing
-> 0" drives the ACTUAL lens axis onto the target whatever `T_link6_cam` turns out to be. The
design is self-correcting against mount error (spec section 6.1's immunity argument).

**The corollary is a prohibition: never add world-frame target position or the 7-D
`left_camera_frame_pose` to this actor.** Either would compose `T_base_cam` and import the
hand-eye error and the open `fx` defect into the policy input, destroying that immunity for
zero information — camera pose is a pure FK function of term 1.

In sim the transform is sound: `ZED_OPTICAL_OFFSET_POS/QUAT` was reconciled with the URDF
chain on 2026-08-14 and they agree to 0.0026 mm / 0.00035 deg. The old "the constant is 90 deg
off" claim is retracted in `dual_piper_vision_env_cfg.py:22-28` — the missing `-1.5708` pitch
was in `left_zed_mount_joint`, not in the constant.

`perception/runtime_calibration.py` is untouched and unreachable from here: a test scans every
`training/**/*.py` for imports of it, and neither new module imports anything from
`perception/`. 155 perception + bridge tests pass as of this pause.

## 7. Open

* **Claude-web feedback was referenced by the user but never pasted.** It may change the plan;
  ask before resuming.
* Uncommitted in `perception/` + `scripts/hw/`: the hand-eye collection work (+854 lines in
  `collect_handeye.py`, +205 in `calibration.py`). Unrelated to this stage, left alone.
