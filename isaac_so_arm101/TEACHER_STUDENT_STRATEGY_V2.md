# Teacher → Student Strategy, v2

**Status:** Authoritative planning document. Replaces `Teacher_Student_Strategy_P1_Pn.md`.
**Date:** 2026-08-18
**Scope:** simulation architecture and feasibility. Hardware work is separated in §14 and §19.

**Evidence tagging used throughout:**

| tag | meaning |
|---|---|
| **FACT** | verified by reading the code cited on the same line, this session |
| **EXISTING** | built and in the repo, but not verified against hardware or not exercised |
| **PROPOSAL** | a design choice made in this document; not yet built, not yet validated |
| **OPEN** | an unresolved question or contradiction; named deliberately, not resolved |

Every `file:line` citation is to the repo as of 2026-08-18. Where a claim rests on an
assumption, the assumption and the experiment that would settle it are named beside it.

**Citation audit (2026-08-19).** Repository citations were re-verified against the working
tree: §2 (actions, observation term order, the three estimator regimes, `STALENESS_CAP`,
reward weights, command box), §4.4, §7.4 (the 12-DOF QP and its inter-arm barrier), §7.5
(camera constants), §7.7 (the prior-frame discrepancy and the two tests that lock it in),
§14 (`_make_read_only`) and the noise-envelope CSV were checked line by line and **no
discrepancy was found**. The ViA citations in §15 date from the 2026-08-18 audit of commit
`1588edb2` and were **not** re-verified — the read-only clone was not retained (§15.2).

---

## 1. Executive summary

The previous strategy assumed the frozen v3 teacher could keep behaving as a closed-loop
controller while a new search policy took over the left camera arm. **That assumption is
false in a specific, checkable way:** v3 emits a 12-D action covering *both* arms
(`training/dual_piper_teacher_env_cfg.py:118-120`) and carries a `left_camera_pointing`
reward (`:252-254`) that explicitly trained the left arm to keep the target in view. The v3
docstring states the dual responsibility outright (`:11-15`). **The frozen teacher already
is a search policy.** A second search policy is not an addition to it; it is a competitor
for the same six actuators.

This document therefore rebuilds the roadmap around one question that must be answered
before any dataset is collected:

> How much left-arm freedom can the frozen v3 teacher tolerate before its right-arm reaching
> degrades?

Four further findings reshape the plan:

1. **The teacher's interface is not `point_cam + confidence`.** It is a world-frame 3-vector
   plus a normalised staleness counter (`training/mdp/dual_piper_teacher_obs.py:126`, `:296`).
   There is no confidence slot in the 51-D observation. Confidence must be *thresholded* into
   staleness semantics at the boundary; the mapping is defined in §16.3.
2. **"Not detected" is not "wait".** Before first acquisition the teacher receives a
   fabricated prior at the centre of its training command box (`:170`) and will drive the
   right arm toward it. There is no gating input that means "do not reach yet".
3. **The current sim camera cannot meet the perception spec.** At 98×70 with a 55° horizontal
   half-FOV (`training/dual_piper_vision_env_cfg.py:88-89`), `fx = 34.3 px`, so one pixel is
   2.04 cm at 0.7 m — the entire 2 cm/axis budget. The target sphere spans 2.45 px against a
   14-px DINOv2 patch.
4. **ViA does not solve the parts we assumed it would.** Its released policy uses
   `obs_horizon: 1` (no observation history at all), reads only the DINOv2 CLS token (no
   spatial information), fine-tunes the backbone, and ships no evaluation code. The reusable
   surface is roughly 100 lines. Full audit in §15.

**Recommended architecture (provisional, gated on P0.2):** Architecture B — the search policy
permanently owns the left arm, frozen v3 owns only the right arm, and the search policy's
actual left-arm action is written into the teacher's `left_last_action` observation slot.
**This recommendation is not yet approved.** It stands or falls on the P0.2 frozen-teacher
compatibility experiment (§7.2) — specifically on its **ORACLE_ESTIMATE** rows, the only mode
in which a failure is attributable to arm ownership rather than to acquisition. §20.4 states
exactly what result would make us abandon it.

> **OUTCOME, 2026-08-19 — naive Architecture B FAILED its gate** (0.409 vs a 0.80·1.000 bar, every
> seed, every amplitude; §7.2 OUTCOME). The mechanism is now resolved and it is **not** what the
> paragraph above assumed: the binding constraint is left-arm **posture**, not arm ownership and
> not the `left_last_action` slot. An external owner driving the arm inside v3's own occupied
> region scores 0.997. v3's occupied region is five joints pinned on their hard stops, outside
> the 0.9 deployment envelope. Full account in §7.2b; there is no recommended architecture at
> present (§6).

**P1 does not start until every P0 gate in §7 has passed.**

---

## 2. What v3 actually does (code-grounded)

### 2.1 Action space — **FACT**

`training/dual_piper_teacher_env_cfg.py:117-120` declares two action terms; they are bound in
`training/dual_piper_teacher_joint_pos_env_cfg.py:59-70`:

```python
left_arm_action  = JointPositionActionCfg(joint_names=["left_joint.*"],  scale=0.50,
                                          use_default_offset=True)
right_arm_action = JointPositionActionCfg(joint_names=["right_joint.*"], scale=0.25,
                                          use_default_offset=True)
```

12-D total, 6 per arm. `use_default_offset=True` means `q_des = Q_DEFAULT + scale · a` —
absolute joint targets anchored at the default pose, **not** deltas from the measured pose.

`Q_DEFAULT` is mirrored deploy-side at `oscbf/dual_arm/dual_policy_deploy.py:115-116` as
`Q_DEFAULT_LEFT = [-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]` and `Q_DEFAULT_RIGHT = [0.0, 0.8, -1.2,
0.0, -0.6, 0.0]`. The left `joint1 = -1.0 rad` is set at
`dual_piper_teacher_joint_pos_env_cfg.py:36-40` specifically so the camera starts facing the
right arm's workspace.

**No action clipping exists anywhere in v3 training.** `DualPiperTeacherPPORunnerCfg`
(`training/agents/rsl_rl_ppo_cfg.py:12-40`) never sets `clip_actions`, and the IsaacLab base
default is `None`. See §4.4 for the consequence.

### 2.2 Observation space — **FACT**

51-D flat, single `policy` group, term order fixed at
`training/dual_piper_teacher_env_cfg.py:126-200` and mirrored deploy-side at
`oscbf/dual_arm/dual_policy_deploy.py:311-326`:

| # | dims | term | source |
|---|---|---|---|
| 1 | 6 | `left_joint_pos_rel` | left arm, relative to default |
| 2 | 6 | `left_joint_vel_rel` | left arm |
| 3 | 6 | **`left_last_action`** | `:143-145`, `action_name="left_arm_action"` |
| 4 | 6 | `right_joint_pos_rel` | right arm |
| 5 | 6 | `right_joint_vel_rel` | right arm |
| 6 | 6 | **`right_last_action`** | `:157-159` |
| 7 | 3 | **`estimated_target_position`** | `:163-175`, **world frame** |
| 8 | 3 | `est_ee_to_target` | `:176-179`, estimate − right EE, world |
| 9 | 1 | **`estimate_staleness`** | `:180`, `min(s,30)/30` |
| 10 | 1 | `inter_arm_min_distance` | `:181-187`, links 3–6 both arms |
| 11 | 7 | `left_camera_frame_pose` | `:188-195`, world pos + wxyz quat |

`enable_corruption = True` (`:197`); observation noise is `Unoise(±0.01)` on the four
proprioceptive terms only.

**Term 3 is the crux of the architecture question.** `left_last_action` is the *policy's own
previous left-arm output*. If a different policy drives the left arm, this slot becomes a
lie unless it is deliberately repopulated. See §5 and §16.4.

### 2.3 The simulated perception model — **FACT**

`training/mdp/dual_piper_teacher_obs.py:126-278`, class `estimated_target_position`
(`ManagerTermBase`). Parameters from `dual_piper_teacher_env_cfg.py:163-175`:
`half_fov_deg=55.0`, `noise_std=0.01`, `bias_mag=0.01`, `extra_dropout_prob` unset (0.0).

Three regimes, at `:241-262`:

| condition | output | staleness |
|---|---|---|
| target inside the 55° cone | `true + bias + noise` | 0 |
| outside cone, after first acquisition | **freeze** last valid estimate | `+= 1` |
| outside cone, never acquired | **box centre**, `:170` | pinned at cap 30 |

- Per-episode bias `~U(−0.01, +0.01)` m/axis, resampled at `reset()` (`:189`).
- Per-step Gaussian `N(0, 0.01)` m/axis, applied only while visible (`:246`).
- **1-step delay** (`:241-242`, `:262-264`) — a read-after-write ordering artifact of the obs
  manager, deliberately *not* replicated in the deploy estimator
  (`perception/estimator.py` module docstring).
- Visibility is a **circular cone** test on `cos_angle > cos(55°)` (`:231`), about optical
  `+Z`, using `ZED_OPTICAL_OFFSET_POS/QUAT` (`dual_piper_teacher_env_cfg.py:64-65`).

`STALENESS_CAP = 30.0` (`:154`); `estimate_staleness` returns `min(s, 30)/30 ∈ [0,1]`
(`:296-299`).

### 2.4 The no-detection prior — **FACT**

`:165-170`:

```python
center_b = 0.5 * (ranges.pos_x[0] + ranges.pos_x[1]), ... same for y, z
self.box_center_w = env.scene.env_origins + center_b
```

With command ranges `pos_x=(0.25,0.40)`, `pos_y=(−0.30,−0.05)`, `pos_z=(0.25,0.45)`
(`dual_piper_teacher_env_cfg.py:102-104`), the prior is **(0.325, −0.175, 0.35)** in the
robot root frame, i.e. the centre of a 0.15 × 0.25 × 0.20 m box.

Two consequences, both load-bearing for this strategy:

- **The teacher's pre-acquisition "search" is a hardcoded prior**, not learned exploration. It
  points the camera at a fixed box centre. It cannot search outside that box, which matters
  for P7 foliage.
- **The right arm reaches that prior.** `est_ee_to_target` (term 8) is computed from the same
  fabricated point, and the reach rewards are always active. Nothing in the 51-D observation
  can express "do not reach yet".

### 2.5 Rewards — **FACT**

`dual_piper_teacher_env_cfg.py:224-282`:

| term | weight | note |
|---|---|---|
| `right_ee_position_tracking` (tanh, std 0.3) | +2.0 | coarse funnel |
| `..._fine` (std 0.1) | +3.0 | |
| `..._ultra` (std 0.02) | +4.0 | |
| **`left_camera_pointing`** (`:252-254`) | **+0.15** | soft cone, `half_fov_deg=55.0` |
| **`inter_arm_collision_penalty`** (`:263-272`) | **−10.0** | threshold 0.05 m, sharpness 50 |
| `action_rate_l2` | −0.001 | |
| `left/right_joint_vel_l2` | −0.0005 each | |

All rewards are **privileged** — they read the true target, never the estimate.

`left_camera_pointing_cone` (`training/mdp/dual_piper_teacher_obs.py:307-345`) returns
`max(0, cosθ − cos 55°)/(1 − cos 55°) ∈ [0,1]`. The `inter_arm_collision_penalty` is the
single largest-magnitude term in the set — **it is what taught v3 not to drive the left arm
into the right one.**

### 2.6 Timing, episode structure, network — **FACT**

- 30 Hz policy: `sim.dt = 1/60`, `decimation = 2` (`:312-316`).
- Episode 20 s; target resamples every 4 s (`:99`).
- `left_joint1` randomised `±0.6 rad` about `−1.0` at reset
  (`dual_piper_teacher_joint_pos_env_cfg.py:74-83`) — deliberately forcing ~⅓ of episodes to
  start with the target outside the cone, "so the teacher learns to search".
- PPO, MLP actor/critic `[256, 128]` ELU, `init_noise_std=1.0`
  (`training/agents/rsl_rl_ppo_cfg.py:22-27`).
- Checkpoint: `logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/exported/policy.pt`;
  `actor.0.weight` is `(256, 51)`, cross-checked at
  `oscbf/dual_arm/dual_policy_deploy.py:11`.

### 2.7 Measured robustness envelope — **FACT, with three caveats**

`scripts/rsl_rl/eval_noise_envelope.py` + `noise_envelope_results.csv`, 24 cells:

| σ (m) | bias (m) | dropout | succ@3cm | succ@5cm |
|---|---|---|---|---|
| 0.01 | 0.01 | 0.0 | 1.00 | 1.00 |
| 0.03 | 0.02 | 0.0 | 0.93 | 1.00 |
| 0.03 | 0.03 | 0.0 | 0.45 | 1.00 |
| 0.05 | 0.03 | 0.1 | **0.15** | 0.98 |

This is the traceable basis for the `bias ≤ 2 cm/axis, σ ≤ 3 cm` acceptance spec. **Three
caveats that this document treats as binding:**

1. **The `verdict` column is uninformative.** `:224` sets `PASS if success_at_5cm > 0.9`. All
   24 cells pass, including the 0.148 cell. Cite `success_at_3cm`, never `verdict`.
2. **Acquisition was excluded by construction.** `--discard_s` defaults to 2.0 (`:39`), so the
   first 2 s of every episode — the acquisition window — is thrown away. **There is no
   measured evidence about how the frozen teacher behaves on a late acquisition.**
3. **Sustained staleness is untested.** `extra_dropout_prob` is an i.i.d. per-step coin flip
   (`training/mdp/dual_piper_teacher_obs.py:232-234`), so `stale_frac` caps at exactly 0.10
   and staleness never exceeds a step or two. Real search produces 60+ consecutive stale
   steps. The envelope says nothing about that regime.

**OPEN:** the error model swept is per-episode-uniform bias plus white Gaussian noise. A
learned perception module's error is viewpoint-correlated — meaning *search motion changes
the bias* — and heavy-tailed. Neither is represented. P4 must re-derive the envelope against
the student's actual error distribution (§11).

### 2.8 The vision env — **EXISTING, never used for training**

`training/dual_piper_vision_env_cfg.py` adds a visible target sphere and a `TiledCamera` to
the v3 env. **The observation group is unchanged at 51-D; neither the image nor the sphere
enters it** (`:222`). This env exists solely for future perception-student data collection.

- `CAMERA_WIDTH = 98`, `CAMERA_HEIGHT = 70` (`:88-89`) — divisible by the DINOv2 patch size 14.
- `CAMERA_HORIZONTAL_APERTURE = 20.955` (`:94`).
- Focal length is *derived* from `self.rewards.left_camera_pointing.params["half_fov_deg"]`
  (`:242-243`) so the rendered field and the visibility flag cannot drift apart in the
  horizontal axis.
- `data_types = ["rgb", "distance_to_image_plane"]` (`:253`) — perpendicular Z, matching what
  the real ZED publishes, deliberately not `distance_to_camera`.
- `num_envs = 16` (`:229`) — rendering is the dominant cost.
- The ZED housing subtree must be hidden before `sim.reset()` (`:171`) or it occludes 44.7% of
  the frame.

**FACT (verified 2026-08-14):** `URDF_OPTICAL_OFFSET_POS/QUAT` (`:131-132`) and
`ZED_OPTICAL_OFFSET_POS/QUAT` (`dual_piper_teacher_env_cfg.py:64-65`) agree to 0.0026 mm and
0.00035°. The rendered image and the visibility flag therefore describe the same optical
frame. **Image↔label pairing for P1 is sound.** This was a genuine blocker and it is closed.

### 2.9 The deployment chain — **EXISTING**

`oscbf/dual_arm/dual_policy_deploy.py`:

```
obs builder (51) → policy.pt → a(12) → q_des = Q_DEFAULT + scale·a
                 → qdot_des = K_BRIDGE·(q_des − q)        :619
                 → qdot_safe = OSCBF QP(q, qdot_des)      :620-621
                 → env.apply_control(qdot_safe)
```

`POLICY_DT = 1/30`, `CONTROL_DT = 0.01`, `K_BRIDGE = 5.0` (`:123-125`). The policy runs at
30 Hz; the filter and command loop run at 100 Hz.

---

## 3. Problems with the previous strategy

| # | Previous claim | Reality | Citation |
|---|---|---|---|
| 1 | A search policy can take the left arm while the teacher stays closed-loop | The teacher *is* the left-arm controller and is rewarded for pointing | `:118-120`, `:252-254` |
| 2 | "Preserve the existing interface: `point_cam + confidence`" | The interface is world-frame xyz + staleness; there is no confidence slot | `mdp/dual_piper_teacher_obs.py:126`, `:296` |
| 3 | Low confidence ⇒ the system waits before reaching | No gating input exists; the right arm reaches the fabricated prior | `:170`, term 8 |
| 4 | The teacher tolerates the perception spec because the sweep says PASS | `PASS` means `succ@5cm > 0.9`; every cell passes | `eval_noise_envelope.py:224` |
| 5 | The teacher handles staleness | Only i.i.d. 1-step staleness was tested; `stale_frac ≤ 0.10` | `:232-234`, CSV |
| 6 | 98×70 suffices for a 2 cm spec | 1 px = 2.04 cm at 0.7 m; the spec is one pixel | `vision_env_cfg.py:88-89` + §8.1 |
| 7 | "FOV edge" is well-defined | Three different fields disagree by up to 19° | §7.6 |
| 8 | P2's reward set is sufficient | It omits any collision term; v3's is weight −10.0 | `:263-265` |
| 9 | §11 hardware list is complete | Omits v3's own deployment defect entirely | §4.4 |
| 10 | ViA supplies the search architecture | ViA has no separable search policy and no observation history | §15 |

---

## 4. Frozen-teacher constraints

### 4.1 What "frozen" means here — **PROPOSAL**

Frozen means: the exported `policy.pt` weights are not retrained, and the 51-D observation
contract, term order, `Q_DEFAULT` anchors and action scales are not altered. It **does not**
mean the teacher's outputs must all be used. Discarding the left-arm half of the output is
compatible with "frozen"; changing the observation the network reads is not.

### 4.2 The observation-consistency obligation — **FACT → PROPOSAL**

Six of the 51 dims (`left_last_action`) are defined as the previous left-arm action. If a
search policy drives the left arm and the teacher's own (discarded) left-arm output is fed
back, the network sees a self-consistent fiction that contradicts `left_joint_pos_rel` and
`left_joint_vel_rel`, which *do* reflect reality. **PROPOSAL:** populate `left_last_action`
with the search policy's actual normalised left-arm action. §16.4 defines the mapping.

### 4.3 The training-distribution boundary — **FACT**

v3 saw left-arm configurations reachable from `Q_DEFAULT_LEFT` under
`reset_joints_by_scale(0.5, 1.5)` plus `left_joint1 ± 0.6 rad`
(`dual_piper_teacher_env_cfg.py:207-213`, `dual_piper_teacher_joint_pos_env_cfg.py:74-83`),
evolving under its own smooth policy at scale 0.5. A search policy sweeping the full joint
range produces left-arm states v3 never saw. **This is the quantity P0.2 measures.**

### 4.4 The deployment caveat — **FACT, and it must not be soft-pedalled**

**v3 remains frozen for the research architecture. This does not mean v3 is the final robust
hardware teacher.** From `oscbf-piper-fork/ACTION_CLIP_findings.md`:

- v3 emits `|a| = 10–12` against a nominal ±1 action space. Nothing clips it — not the action
  term, not the rsl-rl wrapper, not `apply_actions`.
- The 0.9 soft joint envelope was computed into the articulation and **read by no reward,
  termination or observation** during v3 training. It is a deployment-only constraint, 10%
  tighter than anything the policy experienced.
- On hardware OSCBF strips ~97% of commanded magnitude on ~100% of steps; the closed loop
  becomes a relay limit cycle.

The recorded conclusion was that the fix is retraining. v4a was that retrain
(`training/dual_piper_delta_v4a_env_cfg.py`: `clip_actions=1.0`,
`DELTA_SCALE_RAD=0.005` = exactly the 0.15 rad/s deployment clamp) and it **failed to
converge** — `left_camera_pointing` peaked at 0.016 vs v3's 0.11, so `stale_fraction` sat at
87–93% all run. The v4a summary explicitly **exonerates** the action space
(`frac_steps_over_015_rad_s = 0.0000` for all 1500 iterations) and leaves two undistinguished
causes.

**OPEN, and cheap:** one of those two causes is a suspected porting bug in the pointing
reward's weight or shape inside `DualPiperDeltaV4aEnvCfg`. It is a ten-minute code read and
has been open since 2026-08-06. It is not on the critical path for P0 but it is the single
highest-value-per-minute item in the repo.

**Consequence for this document:** the P0–P6 programme is a *simulation* research programme.
Its output is a validated search+perception architecture, not a deployable stack. Real
deployment additionally requires resolving §4.4, and that is tracked separately in §14.

### 4.5 The three learnable pieces, and what stays frozen — **PROPOSAL**

The programme contains exactly three separable capabilities. Conflating them is what made the
previous strategy unmeasurable, so each is named here with an explicit owner.

| capability | question it answers | who owns it in v3 today | status in this plan |
|---|---|---|---|
| **Perception** | *where is the target, and how sure am I?* | a privileged analytic model that reads the true target and adds noise — no pixels are involved (`mdp/dual_piper_teacher_obs.py:126-278`) | **LEARNED** — P1, RGB-D → `point_cam` + `confidence` |
| **Active search** | *where should the camera look next?* | frozen v3's left-arm output, shaped by a weight-0.15 pointing reward over a 0.15 x 0.25 x 0.20 m box (`dual_piper_teacher_env_cfg.py:252-254`, §2.4) | **LEARNED** — P2, left-arm policy |
| **Reaching** | *how does the right arm get to the estimate?* | frozen v3's right-arm output, `a[6:12]` | **FROZEN** — never trained in P0–P6 (§4.1) |

Three consequences worth stating outright:

- **Reaching is never trained in this programme.** Every reach number in this document is the
  frozen v3 checkpoint's number. If reaching proves inadequate, that is a §4.4 finding about
  the checkpoint, not a P-phase deliverable.
- **v3 already performs a weak version of both learned pieces.** It has a target estimate and
  it has a pointing behaviour. The research claim is therefore not "we added search" but
  "learned search beats v3's own pointing in the regimes where v3's structurally cannot work" —
  precisely what §12's A' baseline and §11's exit criterion are built to test.
- **Perception is trained before search, and the ordering is not negotiable.** A search
  policy's reward is a function of what the perception module reports; training both at once
  makes that reward non-stationary and makes any failure unattributable — §10 exists to keep
  search failures and perception failures separable. The reverse order is impossible anyway:
  P1's dataset needs camera viewpoints, and P0.2's condition-C scripted sweeps supply them
  without a trained searcher. **Parallelism is therefore available at the infrastructure
  level, not at the training level** (§18).

---

---

## 5. Candidate architectures

Common to all: perception student emits `point_cam + confidence`; an adapter converts to the
teacher's `estimated_target_position + estimate_staleness` (§16).

### Architecture A — perception student + frozen v3, no search policy

The student replaces the analytic estimator behind the existing interface. v3 keeps both arms
and does its own camera pointing.

| | |
|---|---|
| **Interface** | student → adapter → obs terms 7–9. Nothing else changes. |
| **Advantages** | Zero OOD risk. Zero action-feedback risk. Zero new safety surface. It is the *only* architecture that can be validated without P0.2. Directly isolates perception error from everything else. |
| **Risks** | Delivers no active search. v3's pointing is a soft-cone reward at weight 0.15 over a 0.15×0.25×0.20 m box — it will not find a target outside that box, and cannot handle occlusion by moving. |
| **OOD** | None. |
| **Action feedback** | None — the teacher produces and consumes its own actions. |
| **Safety** | Unchanged; v3's `inter_arm_collision_penalty` still governs the left arm. |

**Verdict: this is the P4 baseline and a mandatory rung, not a dead end.** It is also the
control condition for P0.2 (condition A).

### Architecture B — search owns the left arm permanently; v3 owns the right arm

| | |
|---|---|
| **Interface** | Search → left `q_des`(6). v3 → right `q_des`(6); its left output is discarded. Search's action is written into `left_last_action`. |
| **Advantages** | One owner per arm at all times; no handoff transient. The teacher's left-arm inputs (terms 1, 2, 3) can all be made truthful. Search is free to learn genuine exploration. |
| **Risks** | v3's right-arm policy may be coupled to its own left-arm output through the shared trunk, not merely through the estimate. This is exactly what P0.2 measures. |
| **OOD** | Left-arm proprioception (terms 1–2) can go far outside v3's training distribution during a sweep. `inter_arm_min_distance` (term 10) and `left_camera_frame_pose` (term 11) go OOD with it. |
| **Action feedback** | Solvable and must be solved explicitly — §16.4. |
| **Safety** | v3's collision reward no longer governs the left arm. Requires the OSCBF layer as the *sole* guarantee — §9. |

### Architecture C — search controls the camera until acquisition, then v3 resumes

| | |
|---|---|
| **Interface** | Same as B until an acquisition event; then left-arm authority reverts to v3. |
| **Advantages** | v3 operates in its native mode during the phase that matters most (reaching). |
| **Risks** | **The handoff is the problem.** v3 resumes from a left-arm pose the search policy chose, which is precisely the OOD case, and it resumes *transiently* — the worst time to be OOD, since the reach is starting. |
| **OOD** | Strictly worse than B. In B the teacher's left-arm inputs are at least consistent over time; in C there is a discontinuity in `left_last_action` at the switch instant. |
| **Action feedback** | Two regimes to get right instead of one. |
| **Safety** | Two authority regimes plus a switching condition — more surface, not less. |

**Assessment:** C is intuitively appealing and analytically worse than B. Its only genuine
advantage over B is that v3 keeps pointing the camera during the reach, which matters if the
target can be lost mid-reach. **PROPOSAL:** treat C as a fallback that only becomes
attractive if P0.2 shows B fails specifically because of sustained left-arm OOD *during* the
reach phase, and not otherwise.

### Architecture D — search owns the left arm, right arm externally held until acquisition

B, plus an explicit right-arm HOLD during the search phase (§7.3).

| | |
|---|---|
| **Advantages** | Directly prevents the fabricated-prior reach (§2.4). Cleanly separates "search succeeded" from "reach succeeded" for measurement — which P3/P6 need anyway. |
| **Risks** | The teacher is not closed-loop during HOLD, so at release it starts from a right-arm pose *it* did not produce. That is the same OOD class as C, moved to the other arm. Right-arm state is far less varied at HOLD (it just sits at the pose it was left in), so the risk is smaller — **but it is an assumption**, and P0.3 tests it. |
| **Safety** | HOLD is `apply_control(zeros)`, already implemented (`dual_policy_deploy.py`, `--mode hold`). |

### Architecture E — retrain the teacher without left-arm authority

Explicitly **not preferred** — it violates the frozen-teacher constraint. Recorded here
because it is the honest fallback if P0.2 rejects both B and D, and because v3 needs
retraining for hardware reasons anyway (§4.4). If we ever retrain, doing it *once* to fix both
the action-space defect and the arm-authority split is strictly better than twice.

---

## 6. Recommended architecture

**PROPOSAL, conditional:** **Architecture B, with D's right-arm HOLD as a switchable option**
— i.e. build B, implement HOLD as a flag, and let P0.3 decide whether HOLD is on by default.

Rationale, in order of weight:

1. **B is the only option with a single owner per arm and no handoff transient.** Every
   alternative introduces a discontinuity at exactly the moment the reach begins.
2. **B's central risk is measurable before we commit.** P0.2 answers it in one sweep against
   the existing frozen checkpoint. C's risk (handoff transient) is harder to isolate and
   harder to bound.
3. **B keeps the teacher's observation honest.** `left_last_action` can be made truthful
   (§16.4); terms 1, 2, 10 and 11 are already computed from actual state and stay truthful
   automatically.
4. **HOLD is separable.** Making it a flag rather than an architecture means P0.3 is a
   two-condition experiment, not a redesign.

**This recommendation is provisional and must not be treated as decided.** §20.4 states the
result that would overturn it. If P0.2 rejects B, the ranked fallbacks are D → C → A-only
(ship perception without learned search) → E.

> **SUPERSEDED, 2026-08-19.** P0.2 rejected naive Architecture B (§7.2 OUTCOME). The rationale
> above is preserved unedited as the record of what was believed before the data existed;
> point 2 in particular was correct — the risk was measurable before committing, and it
> materialised. **There is currently no recommended architecture.** §7.2b establishes that the
> obstacle is left-arm *posture* compatibility rather than arm ownership, which makes the ranked
> fallbacks above stale: D and C inherit the same posture problem, since any clamp-legal owner
> of the left arm produces the same out-of-distribution state. The live options are a
> posture-constrained variant (viable in sim, but the tolerated region is outside the 0.9
> deployment envelope), a single retrain (Architecture E, whose cost is unquantified until the
> v4a post-mortem in §4.4 is done), and Architecture A, which is unblocked and is the mandatory
> A′ baseline regardless. **Any successor is a new hypothesis and needs its own gate,
> pre-registered before its evaluation runs.**

---

## 7. P0 feasibility gates

**No P1 dataset collection begins until P0.1–P0.7 have all passed.** Each gate names its
FACT/PROPOSAL status, the assumption it tests, and its exit criterion.

### P0.1 — Left-arm authority contract

**Objective.** Produce one written contract, not a preference.

**Deliverable (PROPOSAL):**

```
LEFT ARM   : owned by the search policy for the entire episode.
             v3's left-arm output (a[0:6]) is computed and DISCARDED.
RIGHT ARM  : owned by frozen v3 (a[6:12]) at all times, subject to the P0.3 HOLD decision.
left_last_action := the search policy's actual normalised left action (§16.4)
right_last_action := v3's own previous right action (unchanged)
```

**Exit criterion.** The contract is written down, and a shape-and-provenance test asserts
that the 51-D vector handed to v3 contains the search policy's left action in dims 12–17.
The test must fail if anyone reconnects v3's own left output.

**Dependency.** None. Do this first — P0.2 cannot be built without it.

### P0.2 — Frozen-v3 compatibility experiment *(the critical gate)*

**Objective.** Determine how much left-arm freedom the frozen v3 teacher tolerates before
right-arm reaching degrades.

**Assumption under test.** *v3's right-arm behaviour depends on the left arm only through the
target estimate and the collision-avoidance channel, not through a learned coupling to its own
left-arm output.* If true, B is viable. If false, B fails.

**Method (FACT — built and smoke-validated 2026-08-19).** Load the frozen checkpoint
(`logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/exported/policy.pt`) deterministic,
in `DualPiperTeacherJointPosEnvCfg_PLAY`. Override the live left-arm action *after* the policy
call and *before* `env.step`, exactly the way `eval_noise_envelope.py:167-172` overrides the
live estimator instance rather than the registered task defaults. Implemented in
`scripts/rsl_rl/eval_frozen_teacher_compat.py`, with the P0.1 contract enforced every step by
`teacher_compat/contract.py::check_left_provenance`. Four conditions:

| cond | left-arm source | purpose |
|---|---|---|
| **A** | v3's own left action (unmodified) | control — must reproduce the CSV baseline |
| **B** | v3's left action + bounded perturbation, `‖δ‖∞ ∈ {0.05, 0.1, 0.2, 0.4}` | graded departure; finds the tolerance knee |
| **C** | scripted sweep of `left_joint1` (and later `joint1+joint4`), amplitude-swept | the realistic "scripted search" baseline; also P5's Baseline B |
| **D** | smooth random left-arm trajectory (OU noise, joint-limited, rate-limited) | upper bound on what an untrained search policy might do |

#### P0.2 evaluation modes — **the methodology correction of 2026-08-19**

**Every condition is run TWICE, in two modes. They answer different questions and only one of
them may be used to decide the architecture.**

| mode | estimator | the question it answers |
|---|---|---|
| **REAL_ESTIMATE** | the normal analytic estimator: FOV cone, per-episode bias, per-step noise, 1-step delay, freeze-on-loss, box-centre prior | *What happens to the whole system when an external left arm actually changes the view?* |
| **ORACLE_ESTIMATE** | the same estimator with the FOV cone bypassed, so the estimate is always available (noise, bias and delay still applied) | *What happens to frozen v3's right-arm control when ONLY left-arm state/action ownership changes?* |

**Why the split is mandatory — FACT, smoke-scale (32 envs, 1 episode, no seeds or CIs; NOT a
result).** Run under REAL_ESTIMATE, conditions C and D collapse to `success_at_3cm` of 0.00 and
0.03 against condition A's 1.00. That number is **uninterpretable as evidence about the
architecture**, because the same run reports `acq_frac = 0.06` and `stale_frac = 0.99`: a
scripted sweep does not point the camera at the target, the estimate therefore stays pinned at
the fabricated box-centre prior for the whole episode, and the right arm reaches *that*. This
is §2.4's predicted failure reproducing exactly — it is a fact about the prior, not about any
coupling between v3's arms. Under ORACLE_ESTIMATE the same conditions score 0.59 and 0.47.

The gap between those two numbers is the point:

- **0.00 → 0.59 is the perception/acquisition channel.** It is real, it matters, and it is
  exactly what P2's search policy exists to fix. It is *not* an argument against Architecture B.
- **1.00 → 0.59 is the residual.** Estimate quality is held fixed across it, so whatever
  remains is attributable to the left-arm state and action going out of distribution — which is
  the coupling P0.2 actually asks about.

Scoring Architecture B on the REAL_ESTIMATE numbers would reject it for a failure of the
scripted sweep, and would have rejected it before the search policy that fixes that failure was
ever built.

**Implementation — EXISTING.** `--oracle_estimate` on the harness sets the estimator's
`force_visible` parameter (`training/mdp/dual_piper_teacher_obs.py`). It is an evaluation-only
control: default `False`, never set by any env cfg under `training/`, and enforced as such by
`teacher_compat/tests/test_oracle_mode.py`. It bypasses the cone only — noise, bias and the
1-step delay still apply, so it makes the estimate *always available*, never *perfect*.

**Measurements, per condition and per mode:**

- right-arm reach error: mean / median / p95 (reuse `eval_noise_envelope.py`'s
  `true_target_and_ee_pos` machinery)
- `success_at_3cm` and `success_at_5cm` — **report 3 cm as the headline**, never `verdict`
- `stale_frac` and mean staleness — and separately, **max consecutive stale steps**, which the
  existing sweep cannot produce
- acquisition: fraction of episodes acquiring at all, and time-to-first-acquisition
- `inter_arm_min_distance`: mean and **minimum over all steps** (the safety number)
- observation consistency: L2 distance between the 51-D vector v3 receives and the vector it
  would have received under condition A, **broken down by term group** — this localises *which*
  input group is going OOD, and is what distinguishes "the estimate got worse" from "the
  left-arm proprioception went OOD"

The staleness and acquisition metrics are only meaningful in REAL_ESTIMATE — ORACLE_ESTIMATE
pins them at zero by construction, which is a useful check that the mode is actually engaged.

**Two corrections to the existing sweep that are mandatory here:**

1. **`--discard_s 0`.** The default 2.0 (`eval_noise_envelope.py:39`) discards the acquisition
   window, which is the phase this experiment is about. NOTE this changes only the
   staleness/acquisition statistics: the error metrics are computed over the trailing window of
   each episode either way, so condition A stays directly comparable to the existing CSV.
2. **Bursty dropout.** A correlated-dropout mode (a two-state Markov chain with mean
   visible/occluded dwell times, `teacher_compat/dropout.py`) alongside the existing i.i.d.
   `extra_dropout_prob`. Without it, staleness never exceeds ~1 step and the sustained-staleness
   regime stays untested. Applies to REAL_ESTIMATE only.

**Exit criterion — ARCHITECTURE DECISION (PROPOSAL), evaluated on ORACLE_ESTIMATE only.**

> Under **ORACLE_ESTIMATE**, condition C at an amplitude that produces genuine viewpoint change
> must hold `success_at_3cm ≥ 0.80` of condition A's value, with
> `min inter_arm_min_distance ≥ 0.05 m`. Condition B must show a monotone, non-cliff
> degradation across `‖δ‖∞` so a tolerance budget can be stated. Condition D bounds the worst
> case and must not breach the clearance floor.
>
> **If C collapses under ORACLE_ESTIMATE while A holds its baseline, Architecture B is
> rejected** — see §20.4. A collapse under REAL_ESTIMATE alone rejects nothing.

**REAL_ESTIMATE criterion — SYSTEM DIAGNOSTIC, not an architecture gate.** The REAL_ESTIMATE
rows are retained and reported as a separate table. They do not gate Architecture B. What they
do is quantify, before P1 and P2 exist, how much of the end-to-end failure is attributable to
acquisition — which is the size of the prize the search policy has to win, and the baseline P4
and P5 will be scored against. A large REAL/ORACLE gap is the *motivation* for P2, not evidence
against B.

**Both modes apply to every condition that is run, including B and D.** Condition B is expected
to be nearly mode-insensitive (it perturbs v3's own pointing rather than replacing it, so
acquisition mostly survives — the smoke run shows `acq_frac = 1.00` at `δ = 0.2` in both modes);
that expectation is itself worth confirming, since a mode-sensitive B would mean even small
perturbations break acquisition, which would be a finding about how brittle v3's pointing is.

#### P0.2 OUTCOME — **FAILED, 2026-08-19**

The criterion above is reproduced verbatim and was **not** modified after seeing data. It was
evaluated on ORACLE_ESTIMATE, 128 envs × 3 episodes, seeds {0,1,2}, frozen checkpoint
`policy.pt` md5 `70916f63a553ac437ddd281839e4846f`.

| ORACLE_ESTIMATE | success_at_3cm | bar = 0.80·A | verdict |
|---|---|---|---|
| A — native v3 | 1.000 ± 0.000 | — | control |
| C — sweep amp 0.15 | 0.409 ± 0.024 | 0.800 | **FAIL** |
| C — sweep amp 0.30 | 0.375 ± 0.014 | 0.800 | **FAIL** |
| C — sweep amp 0.50 | 0.424 ± 0.030 | 0.800 | **FAIL** |

Failed on every seed and every amplitude, Cohen's h ≈ 1.7–1.8. Minimum inter-arm clearance
never fell below 0.062 m against the 0.05 m floor, so the safety half of the criterion passed.

**Scope of the rejection — state precisely, because a rejection stated too broadly will be
quietly ignored later.** What is rejected is *naive Architecture B: an unconstrained,
clamp-legal external left-arm owner driving the frozen v3 checkpoint.* External left-arm
ownership as such is **not** rejected — §7.2b refutes that reading directly.

Under REAL_ESTIMATE, C collapses to 0.000 with `acq_frac` 0.12; per §7.2's own decision rule
that row gates nothing. The bursty-dropout diagnostic gave the first sustained-staleness
measurement in the project: condition A holds 0.674 ± 0.012 through stale runs of 387 steps
(12.9 s).

#### P0.2b — mechanism — **EXPLANATORY, NOT EXCULPATORY**

Five follow-up experiments (45 further runs, same seeds and settings) establish *why* the gate
failed. **None of them changes the verdict above, and none may be used to reinterpret it.**
They exist to inform what hypothesis comes next.

1. **The action slot is a minor channel.** Substituting v3's own native left action into dims
   12–17 while the sweep still drives the arm recovers 22.0% of the gap; a *distribution-matched
   but causally wrong* slot (native actions permuted across envs) recovers 29.5%, i.e. more.
   What little the slot contributes is distributional, not informational.
2. **The intervention path is validated.** Replaying A's own recorded left-action trace through
   the external override reproduces A to 1.24e-9 on mean error, with a bit-exact action
   injection. Every external-left result rests on a sound seam.
3. **The failure is not physical.** Rewriting four left-arm observation groups to A's
   step-aligned values while the arm physically executes the sweep restores A exactly
   (1.15 cm vs A's 1.16 cm, success 1.000). Right-arm tracking deflection is *lower* under the
   sweep (0.276 vs 0.751 rad) and clearance never approached the floor. The degradation is
   entirely observation-mediated.
4. **The dominant channel is left-arm POSITION.** Within the 68.5% carried by left
   proprioception: `left_joint_pos_rel` alone recovers **65.4% ± 1.7%** of the mean-error gap
   and 94.7% of the success gap; `left_joint_vel_rel` alone recovers **−10.5%**, i.e. worse
   than no substitution at all. Interaction +13.6 pp, super-additive. The negative row is the
   kinematic-inconsistency penalty of a single-channel substitution — A's half of the (q, q̇)
   pair with C's other half violates q̇ ≈ dq/dt and cannot occur in any rollout — which bounds
   the confound rather than invalidating the result: position wins while paying that penalty.
5. **An external owner inside v3's own occupied region is fully tolerated.** Holding left
   joints 2–6 at A's measured mean posture and sweeping j1 inside A's band scores **0.997 ±
   0.005**, recovering 99.6% of the gap with the *external* action still in the slot. Its state
   overlap with A is 0.709–0.992 per joint, against 0.007–0.038 for the failing sweep.

**The posture finding — PROPOSAL for how to read all of the above.** v3 parks left joints 2–6
against their hard stops: 0.004–0.045 of range from a stop, outside the 0.9 soft envelope for
64–98% of steps, excursions of 0.12–0.21 rad. Only `left_joint1`, the camera-yaw joint the
pointing reward uses, stays free. Any clamp-legal search trajectory therefore lives in a region
of joint space v3 never occupied, and that — not arm ownership, not the action slot, not
physical coupling — is what breaks the reach.

**The consequence that closes a planned escape route.** The hope was that a slow, rate-limited,
deployment-safe search could stay sufficiently in-distribution. **It cannot, and this is now
measured twice independently.** Condition C already *is* that search — rate-limited to exactly
the 0.15 rad/s deployment clamp — and it scores 0.409. Velocity carries none of the damage
(finding 4), and the in-distribution condition has C's *identical* motion profile (same joint,
amplitude 0.15 rad, period 6.2832 s, joints 2–6 static in both) yet scores 0.997 (finding 5).
Motion profile is not the binding variable; posture is.

**OPEN — the measurement that is still missing.** Every result above tests two postures: v3's
centroid and the `Q_DEFAULT`-centred sweep. There is no tolerance curve between them, so the
*size* of the tolerated region is unknown, and with it whether any deployment-legal posture is
tolerated at all. §7.2's own objective — "how much left-arm freedom does the frozen teacher
tolerate" — is therefore still unanswered in the quantitative sense it asks for.

**OPEN.** This experiment measures the frozen teacher against *externally generated* left-arm
motion. It cannot measure the interaction with a *learned* search policy that co-adapts. That
is P4's job. P0.2 is a necessary, not sufficient, gate.

**OPEN.** ORACLE_ESTIMATE removes the acquisition confound but introduces a mild one of its
own: v3 never trained with an estimate that is fresh while the camera points away, so the
oracle mode is itself slightly off-distribution in the staleness channel (which sits at 0
throughout). The effect is bounded — one of 51 dims, pinned at a value v3 saw constantly during
successful tracking — and it biases *toward* the teacher performing well, so it cannot
manufacture a false rejection of Architecture B. It could in principle mask a real one; if the
oracle rows pass marginally, re-check against a staleness-matched variant before declaring the
gate passed.

### P0.3 — Search-time right-arm behaviour

**Objective.** Decide whether the right arm must be externally held during search.

**FACT the decision rests on.** There is no "wait" mode. Before acquisition the estimate is
the box centre (`:170`) and `est_ee_to_target` points at it, so the right arm reaches a
fabricated point. The existing stale/prior semantics do **not** constitute a wait.

**Method (PROPOSAL).** Two conditions, run inside P0.2's harness so they share the metric code:

- **FREE**: right arm driven by v3 throughout, including pre-acquisition.
- **HOLD**: right arm commanded to zero velocity until an acquisition event (§16.5), then
  released to v3.

Measure, in addition to P0.2's set: right-arm displacement during the pre-acquisition phase;
right-arm error at the *moment of release* vs. steady state; time from release to first
success; and whether HOLD's release transient costs more than FREE's wasted excursion.

**Exit criterion.** A decision with a number behind it, plus the default flag value. **Do not
assume HOLD is correct** — HOLD reintroduces an OOD start for the right arm, and a right arm
that has drifted toward the box centre may in fact be *closer* to the eventual target than one
frozen at `Q_DEFAULT`, since the box centre is the centroid of the target distribution.

### P0.4 — Search safety

**Objective.** Place the search policy's output inside the existing safety stack. **Do not
build a new mechanism.**

**FACT — the existing stack already covers this.** `oscbf/dual_arm/dual_config.py:42-141`,
`DualPiperFullConfig`, is a **12-DOF joint-velocity QP over both arms jointly**:

- `super().__init__(n=2*N_DOF, m=2*N_DOF, ...)` (`:74`); box bounds `±qdot_max` (`:76-77`)
- `h_1` (`:125-141`) concatenates per-arm joint-limit + self-collision + base barriers with
  **`h_inter`** (`:139`), every left collision sphere against every right sphere, minus radii,
  minus `inter_arm_margin`
- `joint_limit_factor` shrinks the joint-limit barrier to a fraction of each joint's range

**PROPOSAL — the seam.** The search policy enters at exactly the same point as the teacher, at
`oscbf/dual_arm/dual_policy_deploy.py:617-621`:

```
q_des[0:6]  ← search policy      (was: v3 a[0:6])
q_des[6:12] ← frozen v3 a[6:12]  (unchanged)
qdot_des = K_BRIDGE · (q_des − q)                    :619
qdot_safe = OSCBF QP(q, qdot_des)      ← ONE filter, both arms   :620-621
env.apply_control(qdot_safe)
```

One filter, one QP, both arms — the inter-arm barrier is already jointly formulated, so it
protects the search policy for free. Nothing new is invented.

**Additional constraints the search policy needs (PROPOSAL):**

- **Rate limit.** v4a established that 0.005 rad/step at 30 Hz = 0.15 rad/s is exactly the
  deployment clamp (`training/dual_piper_delta_v4a_env_cfg.py:76-78`). The search policy should
  be born clamp-legal — this is the one v4a lesson worth inheriting unconditionally, and it
  costs nothing to adopt at design time.
- **Bounded action.** `clip_actions = 1.0` from the start. v3's omission of this is §4.4.
- **A collision reward in training**, not only the QP at runtime. The QP guarantees safety but
  a policy that constantly saturates it learns nothing useful — mirror v3's
  `inter_arm_collision_penalty` shape (`dual_piper_teacher_env_cfg.py:263-272`).
- **A stop/hold behaviour.** `StallAbortGate` (`oscbf/dual_arm/abort_gate.py`) and
  `FilterDiagnostics` (`filter_diag.py`) already exist and already distinguish saturation from
  barrier activity. Reuse them.

**Exit criterion.** A sim run of an untrained (random) search policy through the real
`DualPiperFullConfig` filter, showing `min inter_arm_min_distance` never breaches the margin
and `h_inter` never goes negative.

### P0.5 — Camera resolution study

**Objective.** Choose the P1 rendering resolution from evidence. **Do not assume 98×70 is
sufficient, and do not jump to a huge resolution.**

**FACT — the arithmetic that motivates the study.** With `CAMERA_WIDTH = 98`,
`CAMERA_HORIZONTAL_APERTURE = 20.955`, focal solved for a 55° horizontal half-FOV
(`vision_env_cfg.py:88-94`, `:179-187`), and square pixels (IsaacLab derives
`vertical_aperture = horizontal · H/W`):

| quantity | 98×70 sim | real ZED (fx = 183.23 @ 480×270) |
|---|---|---|
| `fx` | **34.3 px** | 183.2 px |
| cm per pixel @ 0.7 m | **2.04 cm** | 0.38 cm |
| 5 cm target sphere | **2.45 px** | 13.1 px |
| one DINOv2 patch (14 px) @ 0.7 m | **28.6 cm** | 5.3 cm |
| patch grid | 7 × 5 = 35 tokens | — |

**The 2 cm/axis bias spec is one pixel at the current resolution**, and the target lives
inside a fraction of one DINOv2 patch. Matching the real camera's angular resolution at a 55°
half-FOV needs ≈ **523 px** width (37 patches) — a 28× pixel-count increase.

**Method (PROPOSAL).** Sweep patch-divisible resolutions at **fixed FOV** so only sampling
density varies: 98×70 (7×5), 154×112 (11×8), 224×168 (16×12), 308×224 (22×16), 448×322
(32×23), 518×294 (37×21, ≈ real). For each, measure:

1. **target pixels across** — rendered, not computed, at 0.3 / 0.5 / 0.75 m standoffs
2. **DINOv2 patch coverage** — how many patches the target touches; below ~1 patch, a spatial
   head has no gradient to work with
3. **3D localisation error** — the decisive metric. Run the *existing* geometric pipeline
   (`perception/geometry.py:201` `backproject` → `T_link6_optical` → FK → base frame) on
   rendered frames at each resolution and measure recovered-vs-true error. This gives the
   **information-theoretic floor** for P1 independent of any network: no learned student can
   beat the pixel quantisation of its own training images.
4. **projected-pixel precision** — reprojection error of the true target centre, i.e. how much
   of the error is quantisation vs. geometry
5. **rendering / data-collection cost** — ms per `TiledCamera` frame and achievable
   frames/hour at `num_envs = 16` (`:229`), plus storage per 100 k frames

**Exit criterion.** The smallest resolution whose *geometric floor* (metric 3) is comfortably
under the 2 cm/axis budget — proposed as ≤ 0.7 cm, leaving headroom for network error — at an
acceptable throughput. Record the choice with its measured numbers.

**OPEN — a real tension.** Metric 5 will fight metrics 1–4. `num_envs = 16` at 28× the pixels
is a large slowdown, and P1 wants 100–200 k frames. If the study shows the required resolution
is unaffordable, the honest options are (a) fewer, better-chosen frames, (b) a narrower FOV at
the same pixel count (higher `fx`, smaller field — which changes the search problem), or
(c) accepting a looser P1 spec and re-deriving the teacher's envelope for it. Do not resolve
this by wishful throughput estimates.

### P0.6 — FOV / visibility consistency

**Objective.** Make the visibility *label* correspond to the rendered frustum.

**FACT — three fields, and they disagree:**

| field | horizontal half | vertical half | source |
|---|---|---|---|
| estimator visibility flag (**circular cone**) | 55.0° | **55.0°** | `mdp/dual_piper_teacher_obs.py:231` |
| sim render (98×70, square pixels) | 55.0° | **45.6°** | `vision_env_cfg.py:88-94` |
| real ZED (fx 183.23 @ 480×270) | 52.6° | **36.4°** | `CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115` |

The horizontal axis is tied together by construction (`:242-243`). **The vertical axis is
not.** The label says "visible" up to 55° elevation; the renderer stops at 45.6°; the real
camera stops at 36.4°. P2's "target near the FOV edge" curriculum is defined against a
boundary that is off by up to 19° from hardware.

**PROPOSAL.**

1. **P1/P2 visibility labels come from the actual rendered frustum**, computed by projecting
   the target through the camera's intrinsics and testing image bounds plus a depth check —
   not from `cos θ > cos 55°`.
2. **Keep the 55° cone unchanged** where it feeds v3. It is part of the frozen teacher's
   training distribution and changing it would alter the observation contract. The two
   definitions coexist deliberately: cone for the teacher, frustum for the student. This is
   the same two-master discipline as §16.1 and should be enforced the same way — by a test.
3. **Do not claim sim→real FOV matching.** Until the real intrinsics are re-measured (§14),
   the sim frustum is a design choice, not a match. Record it as such.

**Exit criterion.** A frustum-based visibility labeller with a test asserting it disagrees
with the 55° cone exactly where geometry says it should — the disagreement is the point, and
a labeller that silently agrees everywhere is broken.

### P0.7 — Perception / staleness contract

**Objective.** Write the full contract before any data is collected, because the labels depend
on it. Content is in §16. Exit criterion: §16.1–16.6 are written, reviewed, and each has a
test.

**One OPEN item that P0.7 must resolve — a frame contradiction found this session:**

- `perception/geometry.py:9` states the base frame is `left_base_link` and calls it "same as
  the sim env's FK root". **It is not.** The sim's `estimated_target_position` is world-frame,
  derived from `asset.data.root_pos_w`, and the articulation root is the shared `base_link`.
  `left_base_link` sits at `(0, +0.15, 0)` from it (`robots/dual_piper/dual_piper.urdf:10-14`).
- The deploy side handles this correctly for *measurements*:
  `dual_policy_deploy.py` returns `est.point_base + self.offset_left`.
- **But the prior does not survive the same conversion.**
  `perception/estimator.py:92` sets `DEFAULT_PRIOR_POINT_BASE = (0.325, −0.175, 0.35)` —
  numerically the sim's **root-frame** box centre — while documenting it as a `left_base_link`
  quantity. Adding `offset_left` yields `(0.325, −0.025, 0.35)` in the rig frame, **0.15 m
  from the training prior**.
- Two tests currently assert the shifted value
  (`oscbf/dual_arm/tests/test_target_source.py:45`, `:53`), so they lock in the discrepancy
  rather than catching it.

**PROPOSAL:** express the constant in `left_base_link` as `(0.325, −0.325, 0.35)` so that
`+ offset_left` reproduces the training prior exactly, and add a test that asserts round-trip
equality against the sim's `box_center_w` computation rather than against a hand-copied
literal. **This is a pre-existing defect, not something P1 introduces — but P1 would bake it
into every label.**

---

## 8. P1 — Perception student

**Do not begin until P0.1–P0.7 pass.**

**Objective.** RGB-D → `point_cam (3) + confidence (1)`, meeting the acceptance spec, with
honest uncertainty under occlusion.

**Inputs.** Rendered RGB + `distance_to_image_plane` at the P0.5-selected resolution, from
`DualPiperVisionEnvCfg`.

**Outputs.** `point_cam` in the optical frame (metres) and `confidence ∈ [0,1]`.

**Frozen.** v3 teacher; the nominal camera transform; the 51-D contract; the DINOv2 backbone
(**PROPOSAL** — ViA fine-tunes theirs, §15; on a smoke-scale dataset a frozen backbone is the
lower-variance choice and freezing is also what makes the smoke run cheap).

**Trained.** The depth encoder and the two heads.

### 8.1 Architecture — **PROPOSAL**

DINOv2 ViT-S/14, **patch tokens** (`x_norm_patchtokens`, `(B, N, 384)`), **not** the CLS
token. This is the single most important correction from the ViA audit: ViA reads
`x_norm_clstoken` (`via_diffusion_policy/train_via.py:337`, `:422`), one global 384-D vector
that is deliberately spatially invariant. You cannot regress a 2 cm position from a descriptor
built to discard position.

A small depth encoder over the aligned depth map, fused with the patch grid, then two heads:
a spatial head for `point_cam` and a scalar head for `confidence`.

### 8.2 Dataset

Sources, mixed deliberately: teacher rollouts (on-distribution), scripted camera sweeps
(coverage), randomised camera poses (tails). Frames are labelled with camera pose, joint
state, true target position, **frustum-derived visibility state** (§7.6), the occlusion
fraction, and ground-truth `point_cam`.

**Sequencing.** A small smoke dataset first — enough to validate the pipeline end to end and
to check that the P0.5 resolution actually delivers its predicted floor on *learned* output,
not just geometric recovery. **The 100–200 k collection does not start until the smoke run
reproduces the P0.5 geometric floor within a stated factor.**

### 8.3 Visibility regimes and losses — **PROPOSAL**

Three regimes, defined by frustum geometry plus a rendered occlusion fraction:

| regime | definition | `point_cam` loss | `confidence` target |
|---|---|---|---|
| **CLEAR** | in frustum, occlusion < τ_lo | active | high |
| **PARTIAL** | in frustum, τ_lo ≤ occlusion ≤ τ_hi | active, **down-weighted by visible fraction** | graded — this is where calibration is actually tested |
| **HIDDEN** | out of frustum, or occlusion > τ_hi | **masked out entirely** | low |

The position loss is **masked**, not down-weighted to zero by a soft factor: a fully hidden
target contributes no position gradient at all. This is the mechanism that prevents
hallucination — a network that is never asked to guess a hidden target's position does not
learn to.

**Reporting rule.** Position error and confidence calibration are reported **separately and
never summed into one headline number.** A model that hallucinates confidently must be
visible as such in the metrics; a combined scalar hides exactly that failure.

**OPEN.** τ_lo and τ_hi are not yet chosen. They should be set from the P0.5 study — the
occlusion fraction at which the geometric floor itself degrades past the budget is the natural
τ_hi, rather than a round number.

### 8.4 Metrics and exit criteria

| metric | target |
|---|---|
| bias, per axis, CLEAR | ≤ 2 cm |
| σ, CLEAR | ≤ 3 cm |
| valid-detection rate, CLEAR | ≥ 90% |
| **false-high-confidence rate, HIDDEN** | **the headline safety metric** — near zero |
| confidence calibration (ECE or reliability curve) | monotone, no over-confidence in PARTIAL |
| position error vs. occlusion fraction | graded, no cliff |
| depth-vs-PnP disagreement where both available | reuse `estimator.py`'s `ROUTE_DISAGREEMENT_MAX_M = 0.01` |

The first three come from the teacher's noise envelope (§2.7) — **but see §11 on why meeting
them is not sufficient.**

**Dependencies.** P0.1–P0.7.

---

## 9. P2 — Search policy

**Objective.** Move the left camera arm until the target is observable and confidently
localised.

**Inputs (PROPOSAL).** Perception student output (`point_cam`, `confidence`), left-arm
proprioception, and — see below — optionally a short observation history.

**Outputs.** Left-arm action, bounded, clamp-legal, entering the OSCBF QP at the §7.4 seam.

**Frozen.** Perception student (from P1); v3; the safety stack.

**Trained.** The search policy only.

**Dataset / environment.** None in the supervised sense — P2 is on-policy RL in
`DualPiperVisionEnvCfg` with the P1 student in the loop as a frozen sensor. The equivalent of a
dataset is the §9.4 curriculum: the *distribution of initial camera poses and target
placements*, which is the one thing that determines what search behaviour is learnable.

### 9.1 Observation history — **OPEN, and the ViA audit inverts the prior assumption**

The previous strategy argued for temporal history because "a single image may say only *I do
not see the target*". **ViA is a direct counter-example.** All three released configs set
`obs_horizon: 1` (`via_diffusion_policy/config/*.yaml`); the observation deque holds one
frame. ViA achieves searching, tracking and focusing behaviour with **no observation history
at all**, placing its temporal structure entirely on the action side: predict 16 steps,
execute 8, replan (`pred_horizon: 16`, `action_horizon: 8`).

**PROPOSAL.** Train the single-frame variant first — one frame plus proprioception, with
action chunking. Make history an **ablation that has to earn its place**, not a premise. It is
the cheaper experiment and ViA is evidence it may suffice.

**Caveat (honest).** ViA's camera is a wide-FOV iPhone on a 6-DoF neck with human
demonstrations; ours is a narrow wrist-mounted ZED on a 6-DoF arm trained by RL. The transfer
is plausible, not established. The ablation is the point.

### 9.2 Action representation — **OPEN**

Two candidates:

- **(a) Joint-space delta**, 6-D, at the v4a-established scale of 0.005 rad/step = 0.15 rad/s
  (`dual_piper_delta_v4a_env_cfg.py:76-78`). Simplest; born clamp-legal; feeds `q_des` directly.
- **(b) Absolute Cartesian optical-frame pose target**, the ViA representation
  (`src/robot_controller_node.py:618-627` — position + quaternion, tracked by a Cartesian
  controller). Requires a Jacobian/IK layer, which **already exists** in
  `oscbf/dual_arm/visual_track_task.py`: it forms velocities in the optical frame, lifts them
  to world via the camera rotation, maps through the optical-link Jacobian, and hands the
  result to the same dual-arm OSCBF filter.

**PROPOSAL.** Start with (a) — fewer moving parts, and it feeds the existing seam unchanged.
Record (b) as a live alternative worth trying if (a) explores poorly, since a camera-pose
action space makes "look there" a single action rather than a six-joint coordination problem.

### 9.3 Rewards — **PROPOSAL**

Acquisition (target enters the frustum with sufficient confidence); confidence improvement;
view maintenance once acquired; time-to-acquisition penalty; motion economy;
**and an inter-arm collision penalty mirroring v3's shape**
(`dual_piper_teacher_env_cfg.py:263-272`, weight −10.0). The previous strategy's reward list
omitted collision entirely — on a rig with 0.32 m base separation, a search policy free to
sweep the left arm is a collision generator, and the QP alone (which guarantees safety but
teaches nothing) is not a substitute during training.

**Explicitly not** an action-distillation term against v3's left-arm output. That would
recreate the teacher's box-centre prior as the search target.

### 9.4 Curriculum

Near-FOV-edge → outside FOV → partial occlusion → full occlusion. **Edges are defined by the
frustum, not the 55° cone** (§7.6).

### 9.5 Exit criteria

Acquisition succeeds from each curriculum stage; acquisition is *reliable* (§16.5, sustained,
not a single lucky frame); search time and camera travel are measured;
`min inter_arm_min_distance` never breaches the margin.

**Dependencies.** P1 complete and frozen; P0.4 seam built.

---

## 10. P3 — Search-only evaluation

**Objective.** Evaluate search + frozen perception *without* the teacher in the loop, so
search failures are not confused with reach failures.

**Inputs.** Rendered RGB-D at the P0.5-selected resolution plus left-arm proprioception. **The
frozen v3 teacher is not loaded at all** and the right arm is parked at `Q_DEFAULT_RIGHT` —
that absence is what makes this phase attributable.

**Outputs.** Per-episode acquisition traces: time-to-acquisition, camera trajectory,
confidence history, and the estimate at the acquisition instant.

**Frozen.** Perception student, search policy, safety stack. **Trained.** Nothing.

**Dataset.** None — closed-loop evaluation in `DualPiperVisionEnvCfg` over a fixed seed set
covering every P2 curriculum stage, **plus held-out target placements P2 never trained on**, so
generalisation is separated from memorisation.

**Metrics.** Search success rate; time-to-first-reliable-detection; camera travel to
acquisition; **false-acquisition rate**; target position error at the acquisition instant;
minimum inter-arm clearance.

**Exit criterion.** Acquisition rate and false-acquisition rate meet stated thresholds across
all curriculum stages, with the right arm out of the picture entirely.

**Dependencies.** P2 complete and frozen; P0.6's frustum labeller — acquisition ground truth
is a frustum test, never the 55 deg cone.

**Note.** ViA supplies **nothing** here — it ships no evaluation code at all beyond
`val_epoch_action_error` (action MSE on one held-out episode,
`via_diffusion_policy/train_via.py:378`). This metric suite is built from scratch.

---

## 11. P4 — Search + frozen v3 integration

**Objective.** Close the loop: search → acquire → frozen v3 reaches.

**Inputs.** Rendered RGB-D at the P0.5 resolution; both arms' proprioception; the §16 adapter
converting `point_cam` + `confidence` into obs dims 36-41 and the staleness scalar.

**Outputs.** End-to-end episode traces, plus — the deliverable that matters — a **tabulated
empirical error distribution of the student's estimate as a function of camera pose**, which
feeds the envelope re-derivation below.

**Frozen.** Everything. **Trained.** Nothing. This is an integration and measurement phase.

**Dataset.** None for training; the logged error distribution is a *product* of this phase, not
an input to it.

**Method.** Ladder of difficulty: visible → partial → near-FOV-edge → outside FOV → fully
hidden. Architecture per §6, with the P0.3 HOLD decision applied.

**The measurement that P4 exists for — PROPOSAL.** Re-derive the teacher's tolerance envelope
against the *student's actual error distribution*, not the analytic one. §2.7 established that
the existing sweep used per-episode-uniform bias plus white Gaussian noise with i.i.d. dropout.
The student's errors will be **viewpoint-correlated** (so search motion changes the bias),
**heavy-tailed** (occasional gross latch-on to a distractor), and **bursty in dropout**
(60+ consecutive stale steps). Meeting the §8.4 spec on i.i.d. statistics does not imply
meeting it in closed loop.

Concretely: log the student's error as a function of camera pose during P4, fit or tabulate it,
and re-run the P0.2 harness driving `estimated_target_position` from that empirical
distribution. If reach success drops relative to the analytic-noise baseline at the same
nominal bias/σ, the spec in §8.4 is insufficient and must be tightened — that is a finding,
not a failure.

**Metrics.** Everything from P3, plus final reach error, reach success rate, total
time-to-reach, and a failure attribution split: search / perception / reach.

**Exit criterion.** End-to-end success at the "visible" and "near-edge" stages at least
matches Architecture A (perception student + native v3 pointing), and exceeds it at the
"outside FOV" and "hidden" stages. **If learned search does not beat A where A structurally
cannot work, the architecture has not earned its complexity.**

**Dependencies.** P3 complete; P0.2's verdict (not merely its completion); P0.3's HOLD decision
applied; the §16.2-16.5 adapter built and tested.

---

## 12. P5 — Baselines

**Objective.** Establish what learned search is actually worth, by holding every other
component fixed and varying only the camera-control strategy.

**Inputs / Outputs.** Identical to P4 in every respect except the left-arm controller.

**Frozen.** Perception student, frozen v3, safety stack, seeds, target sequences.
**Trained.** Nothing. **Dataset.** None — evaluation only, on P4's seed set.

| | strategy | source |
|---|---|---|
| **A** | Fixed camera — left arm held at `Q_DEFAULT_LEFT` | trivial |
| **A′** | **Native v3 pointing** — v3 drives its own left arm | the honest baseline the old plan omitted |
| **B** | Scripted sweep — the P0.2 condition-C trajectories, reused | free from P0.2 |
| **C** | Learned search | P2 |

**A′ is the baseline that matters and the previous strategy did not list it.** v3 already
points the camera, driven by a reward at weight 0.15. Beating a *fixed* camera is a low bar;
beating **v3's own learned pointing** is the actual research claim. Reporting only against A
and B would overstate the contribution.

**Metrics.** P3's search set plus P4's manipulation set, identical harness, identical seeds.

**Exit criterion.** All four arms reported on one harness, with C beating A' at the "outside
FOV" and "hidden" stages. **C ≈ A' everywhere is a publishable negative result and a §20.4
trigger, not a tuning problem.**

**Dependencies.** P4 complete; P0.2's condition-C trajectories — Baseline B *is* those
trajectories, reused rather than rebuilt.

---

## 13. P6 — Full search → acquire → reach evaluation

**Objective.** The headline experiment: end-to-end search → acquire → reach across six
controlled difficulty levels — visible; partial occlusion; near FOV boundary; outside FOV;
fully hidden; and cluttered/foliage occlusion once P7's environment assets exist.

**Inputs.** Rendered RGB-D plus both arms' proprioception; targets drawn per difficulty level.
**Outputs.** The full ladder, reported per level with failure attribution.

**Frozen.** Everything — perception student, search policy, v3, safety stack.
**Trained.** Nothing. **Dataset.** None — evaluation only.

**Metrics.** Grouped as search / perception / manipulation, with explicit failure attribution
on every failed episode.

**Exit criterion.** The full ladder reported alongside the P5 baselines, with confidence
intervals across seeds — not point estimates from a single seed.

**Dependencies.** P4 and P5 complete; the foliage level additionally depends on P7's assets.

**Foliage extension.** Its purpose is to displace leaves aside and expose an occluded fruit —
not leaf detachment. **OPEN:** foliage targets will sit outside the teacher's
0.15 × 0.25 × 0.20 m command box, which means the frozen teacher's pre-acquisition prior
(§2.4) points somewhere structurally wrong. This may be the point at which the frozen-teacher
constraint stops paying for itself; flag it now rather than discovering it at P7.

---

## 14. P7 — Hardware, calibration, sim-to-real

**None of this blocks P0–P6.** Simulation development proceeds in parallel.

**Objective.** Establish that the sim-validated stack survives contact with the real rig.
**Inputs.** The frozen P1 perception student, the frozen P2 search policy, real ZED frames,
real joint feedback. **Outputs.** Measured intrinsics, a validated `T_link6_cam`, and a real
closed-loop benchmark against the §8.4 spec. **Frozen.** Everything from P0–P6.
**Trained.** Nothing — if retraining proves necessary here, that is a §4.4/§20.4 decision, not
a P7 task. **Dataset.** Real hand-eye pose set (C1's LOO validation applies to it).
**Metrics.** Measured `fx`/`fy` against the recorded 5.8% defect; hand-eye LOO residual
(`calibration.py:214`); real estimator bias/σ against the §8.4 spec; sim-vs-real frustum
agreement (§7.6); and, for deployment, OSCBF intervention fraction (§4.4).

**Exit criterion.** The real calibrated estimator meets the §8.4 CLEAR spec on physical
frames, and the sim/real frustum discrepancy is *measured and recorded* — not assumed away.
Real closed-loop deployment has an additional, separate gate: §4.4.

**Dependencies.** Physical hardware; §4.4 unresolved for real deployment of *any* architecture.

**Preserved and not to be weakened (EXISTING):**

- **B — runtime calibration override.** `perception/runtime_calibration.py`. Measured values
  override nominal **by parameter, never globally** (`:105` `resolve_T_link6_cam`, `:115`
  `resolve_K`). `focal_scale` applies to `fx`/`fy` only, because the recorded defect is a
  scale error and the ZED SDK rescales `K` with publish resolution.
- **A2 — PnP-vs-depth quality signal.** `perception/estimator.py`, `ROUTE_DISAGREEMENT_MAX_M
  = 0.01`, `quality ∈ {ok, suspect, unchecked}`. It **reports, never rejects** — deliberately,
  because dropping frames would introduce a non-geometric dropout mode the policy never
  trained against.
- **C1 — leave-one-out hand-eye validation.** `perception/calibration.py:214`
  `leave_one_out_handeye`, plus `pose_set_quality` (`:88`) and `solve_hand_eye` (`:44`).

**The two-master rule — restated verbatim and not weakened:**

```
nominal camera transform  → policy / training geometry   (ZED_OPTICAL_OFFSET_*,
                                                          geometry.LEFT_LINK6_TO_OPTICAL_*)
measured hand-eye         → runtime estimator ONLY       (RuntimeCalibration, parameter-passed)
```

**Hardware-gated work:** real ZED intrinsics confirmation (the recorded 5.8% `fx` defect must
be settled *before* hand-eye, or hand-eye banks a lens error as a mount); joint-feedback
integrity; hand-eye capture; real calibrated-estimator benchmark; real closed-loop deployment.

**FACT, correcting the record:** `collect_handeye.py:928` calls
`_piper_reader()._make_read_only(piper)`, which resolves correctly — `_make_read_only` is
defined at `scripts/hw/piper_reader.py:56` and `_piper_reader()` (`collect_handeye.py:83`)
returns that module. A previously recorded "undefined name blocks all live capture" claim was
wrong. Live capture is still un-run, but for want of hardware.

**Separately tracked risk (§4.4):** v3's action-magnitude / OSCBF-intervention defect. Real
deployment of *any* architecture in this document additionally requires resolving it.

---

## 15. ViA reuse map

Audited read-only at commit `1588edb2` (21 Apr 2026), cloned to scratchpad only. **ViA is not
in the workspace** and nothing was copied. Licence: **MIT** for code, CC BY 4.0 for non-code.
**The clone was not retained** — the line numbers below are from that audit and were not
re-verified on 2026-08-19. Re-clone at the pinned commit before acting on §15.2, and confirm
the line ranges still hold.

### 15.1 Component classification

| # | ViA component | Path | Grade | Disposition |
|---|---|---|---|---|
| 1 | DINOv2 backbone | `via_diffusion_policy/train_via.py:238-239` | **C** | Concept only — 3 lines of `torch.hub`; uses CLS token, which is wrong for us |
| 2 | Dataset representation | `data_collection/raw_data_process.py:713-727` | **B**/**D** | Keep the zarr + `episode_ends` pattern; discard the 732-line ROS1/ARX5/iPhone processor |
| 3 | Temporal / history | configs, `obs_horizon: 1` | **C** | Negative evidence — see §9.1 |
| 4 | Neck action representation | `src/robot_controller_node.py:618-627` | **C** | The representation (absolute Cartesian camera pose) transfers; the ARX5/ROS1 code does not |
| 5 | Policy architecture | `via_diffusion_policy/models.py` | **D** + **A** | Diffusion UNet excluded by constraint; `replace_bn_with_gn` (`:25-74`) reusable |
| 6 | Loss functions | `train_via.py:452` | **D** | One `mse_loss(noise_pred, noise)`. Nothing maps to P1 |
| 7 | Training loop | `train_via.py:290-477` | **B** | Skeleton only (EMA, warmup-cosine, periodic val, checkpointing); rewrite, don't import |
| 8 | Evaluation | `train_via.py:378` | **D** | Only action MSE. **No task metrics exist.** P3/P5/P6 built from scratch |
| 9 | Checkpoint / config | `via_diffusion_policy/config/*.yaml` | **C** | Negative lesson — see below |
| 10 | Utilities | `via_diffusion_policy/utils.py` | **A**/**B** | The only file worth vendoring |

### 15.2 What we actually take

| path | lines | deps | effort | notes |
|---|---|---|---|---|
| `via_diffusion_policy/utils.py:4-48` — `create_sample_indices`, `sample_sequence` | ~50 | numpy | 1–2 h | **A.** Episode-aware windowed sampling with edge padding. Output-agnostic — works unchanged for a perception dataset. Take verbatim; add tests for the padding branches |
| `via_diffusion_policy/utils.py:51-77` — `get_data_stats`, `normalize_data` | ~27 | numpy | 1 h | **B.** Pattern only. **Do not route `point_cam` through min-max normalisation** — keep it in metres so the loss reads in centimetres and the 2 cm spec stays legible |
| `via_diffusion_policy/models.py:25-74` — `replace_bn_with_gn` | ~50 | torch.nn | 1 h | **A**, only if P1's depth branch is a ResNet |

Total: **under 100 lines** out of a 687 MB clone.

`normalize_image_imagenet` (`utils.py:84-138`) **mutates its input in place** while also
returning it — read before use.

### 15.3 What we explicitly do not reuse

- The end-to-end Diffusion Policy visuomotor architecture (excluded by constraint).
- **Human teleoperation / demonstration assumptions.** ViA is behaviour cloning from VR
  demonstrations; we are not adopting that supervision model.
- Anything that would replace the frozen v3 teacher.
- `arx5-sdk` (26 MB), `data_collection/` (472 MB), `async_point_cloud_render/` (28 MB),
  `hardware/` (27 MB CAD), all of `src/` (ROS1 nodes for a different robot).
- The CLS-token feature choice, and the fine-tuned-backbone choice — both reconsidered
  independently in §8.1.

### 15.4 Three lessons ViA supplies that are worth more than its code

1. **No observation history was needed** for searching/tracking/focusing behaviour (§9.1).
2. **Action chunking** (predict 16, execute 8) is a real alternative to per-step actions for a
   search policy, and is where ViA's temporal structure actually lives.
3. **Negative lesson on checkpoints.** ViA saves a bare `state_dict()` (`train_via.py:392`)
   and recomputes normalisation `stats` from the training zarr at rollout time — a checkpoint
   that cannot be deployed without its training set. **Our P1 checkpoints must embed the
   normalisation stats, the camera intrinsics, and the rendered FOV they were trained at.**
   Those three are exactly what a sim-to-real handoff otherwise gets silently wrong.

### 15.5 Licensing — **PROPOSAL**

MIT permits reuse with retained notice. If we vendor the ~100 lines: place them in a dedicated
module headed `Adapted from Vision in Action — github.com/haoyu-x/vision-in-action — MIT
© 2025 Haoyu Xiong`, and add the full MIT text to `THIRD_PARTY_LICENSES`. **Also name the
upstream lineage** — those functions and the ResNet/GroupNorm helpers derive from Chi et al.'s
`diffusion_policy` (also MIT); attributing only ViA would be incomplete. We take no CC BY 4.0
material.

**OPEN:** the DINOv2 *weights* licence is a separate question and was not verified this
session. Settle it before anything ships. Also: `torch.hub.load('facebookresearch/dinov2', …)`
fetches code from GitHub at run time — non-reproducible; pin a commit or vendor the weights.

---

## 16. Interfaces and contracts

### 16.1 Two masters, two transforms — **EXISTING, not to be weakened**

```
nominal T_link6_optical → v3's left_camera_frame_pose observation (term 11), and the
                          sim's visibility geometry
measured T_link6_cam    → the runtime estimator's own chain, parameter-passed only
```

Enforced today by `runtime_calibration.py` (no global mutation) and an import-graph test over
`training/`. **A third master is now added by P0.6** — the frustum-based visibility labeller
for P1/P2 — and it must be enforced the same way: the 55° cone stays with the teacher, the
frustum goes to the student, and a test asserts they are different functions.

### 16.2 `point_cam` → `estimated_target_position` — **PROPOSAL**

```
point_cam (optical frame, metres)
  → T_base_optical = FK(left joints) @ T_link6_cam      [measured, runtime only]
  → point in left_base_link
  → + offset_left = (0, +0.15, 0)                       [urdf:10-14]
  → estimated_target_position (world / rig frame)       → obs dims 36–38
  → est_ee_to_target = estimate − right_link6 origin    → obs dims 39–41
```

Two existing traps this must not fall into, both already documented deploy-side:
`right_link6` is the **raw link origin**, not `ee_position()` (which adds a 20 cm gripper-TCP
offset); and `OFFSET_LEFT` means opposite things in two modules
(`dual_policy_deploy.py:87-95`).

### 16.3 `confidence` → `estimate_staleness` — **PROPOSAL, and it is a threshold, not a rename**

The 51-D observation has **no confidence slot**. Staleness is a step counter,
`min(s, 30)/30` (`mdp/dual_piper_teacher_obs.py:296-299`). The only lawful mapping is:

```
if confidence > τ_detect:      staleness := 0;   estimate := new point       [FRESH]
elif acquired_this_episode:    staleness += 1;   estimate := last valid      [HOLD]
else:                          staleness := 30;  estimate := prior           [PRIOR]
```

This is exactly the three-regime structure the sim estimator implements at `:241-262` and the
deploy estimator mirrors term for term. **Consequences to state plainly:**

- Confidence is **thresholded away** at the teacher boundary. All of P1's calibration work
  serves P2 and P3, where confidence is consumed as a continuous quantity — not P4.
- `τ_detect` is a **new hyperparameter with no precedent**, and it trades false acquisitions
  against missed ones. It must be chosen on P3's false-acquisition metric, not guessed.
- A student emitting `confidence = 0.4` maps to nothing v3 ever saw. That is inherent to the
  interface, not a defect in the mapping.

### 16.4 `left_last_action` under Architecture B — **PROPOSAL**

v3 was trained on `left_last_action = a_left ∈ ℝ⁶`, the normalised action such that
`q_des = Q_DEFAULT_LEFT + 0.5 · a_left`. If the search policy owns the left arm, invert its
command into the same normalisation:

```
a_left_equivalent = (q_des_search − Q_DEFAULT_LEFT) / 0.5      → obs dims 12–17
```

**Why this and not the alternatives.** Feeding zeros makes the teacher believe the left arm is
holding still while terms 1–2 show it moving. Feeding v3's own discarded output makes it
believe it is driving an arm it is not. The inversion is the only option that keeps all three
left-arm term groups mutually consistent.

**OPEN.** If the search policy's action space is Cartesian (§9.2 option b), the inversion is
through IK and may be ill-posed. Another reason to start with joint-space deltas.

### 16.5 Acquisition event — **PROPOSAL**

An acquisition event requires **`confidence > τ_detect` sustained for N consecutive policy
steps** with a spatially consistent estimate — not a single high-confidence frame. One
accidental false positive must not flip the system into reach mode. N and τ_detect are tuned
on P3's false-acquisition rate.

### 16.6 Arm ownership — **PROPOSAL** (per §6, pending P0.2)

```
LEFT  : search policy, whole episode.  v3's a[0:6] computed and discarded.
RIGHT : frozen v3 a[6:12], subject to the P0.3 HOLD decision.
BOTH  : q_des → K_BRIDGE·(q_des − q) → one 12-DOF OSCBF QP → apply_control
```

---

## 17. Metrics and acceptance criteria

| phase | headline metric | target |
|---|---|---|
| P0.2 | right-arm `success_at_3cm` under scripted sweep vs. native v3, **ORACLE_ESTIMATE** | ≥ 0.80 of baseline |
| P0.2 | `min inter_arm_min_distance`, all conditions, both modes | ≥ 0.05 m |
| P0.2 | REAL_ESTIMATE rows (`acq_frac`, `stale_frac`, REAL-vs-ORACLE gap) | diagnostic — **no gate**, §7.2 |
| P0.5 | geometric localisation floor at chosen resolution | ≤ 0.7 cm |
| P1 | bias / σ / detection rate, CLEAR | ≤ 2 cm / ≤ 3 cm / ≥ 90% |
| P1 | false-high-confidence rate, HIDDEN | ≈ 0 |
| P3 | acquisition rate, per curriculum stage | stated per stage |
| P3 | false-acquisition rate | ≈ 0 |
| P4 | end-to-end reach success vs. Architecture A | ≥ A when visible; **>** A when hidden |
| P5 | learned search vs. **native v3 pointing (A′)** | must beat A′, not just fixed camera |

**Two reporting rules that are part of the contract, not style preferences:**

1. **Never cite `verdict` from the noise-envelope CSV.** It is `success_at_5cm > 0.9` and
   every cell passes (`eval_noise_envelope.py:224`).
2. **Never sum position error and confidence calibration** into one number. The failure mode
   that matters — confident hallucination — is invisible in a combined scalar.

---

## 18. What can run in parallel

| track | contents | blocked by |
|---|---|---|
| **1 — Feasibility** | P0.1 → P0.2 → P0.3 | nothing; **start here** |
| **2 — Rendering** | P0.5 resolution study, P0.6 frustum labeller | nothing; independent of track 1 |
| **3 — Contracts** | P0.7, incl. the §7.7 prior-frame fix; ViA vendoring + attribution | nothing |
| **4 — Safety** | P0.4 seam + random-policy safety run | needs P0.1's contract only |
| **5 — Infrastructure** | dataset writer, occlusion curriculum generator, P3 metric harness | needs P0.5 + P0.6 |

Tracks 1, 2 and 3 are genuinely independent and should run concurrently. **P1 depends on all
of them.** P2 depends on P1 being frozen. P4 depends on P0.2's verdict, not merely its
completion.

---

## 19. What must wait for hardware

Real ZED intrinsics confirmation (settle the 5.8% `fx` defect **before** hand-eye); joint
feedback integrity validation; hand-eye capture and its LOO validation on real poses; real
calibrated-estimator benchmark against the acceptance spec; sim→real FOV confirmation (§7.6 —
**do not claim matching until measured**); real closed-loop deployment, which additionally
requires §4.4.

**Nothing in P0–P6 is blocked by any of it.**

---

## 20. Exact next actions

### 20.1 Current recommended architecture

**Architecture B — search owns the left arm permanently, frozen v3 owns the right arm, with
`left_last_action` repopulated from the search policy's actual action (§16.4), and D's
right-arm HOLD available as a flag.**

**Status: REJECTED, 2026-08-19.** P0.2 failed (§7.2 OUTCOME). The architecture named above is
recorded as what was proposed, not as what is recommended — see §6 for why the ranked fallbacks
are stale too, and §7.2b for the mechanism. **No architecture is currently recommended.** The
next decision needs the posture-tolerance measurement named in §20.3.

### 20.2 Current blockers

1. **P0.2 answered; the architecture question is now open.** Naive B failed and the cause is
   left-arm posture (§7.2b). What is missing is the *size* of the tolerated posture region, and
   whether any part of it is inside the 0.9 deployment envelope.
1b. **§4.4 has moved onto the critical path.** v3's saturated actions are the reason its posture
   is envelope-illegal, so the deployment defect now blocks the research architecture too. The
   v4a post-mortem gates any retrain estimate.
2. **Resolution unresolved** — 98×70 gives `fx = 34.3 px`, making the 2 cm spec one pixel.
   Collecting a dataset now would bake in a ceiling above the acceptance spec.
3. **Visibility labels ill-defined** — three FOVs disagreeing by up to 19° vertically.
4. **Prior-frame discrepancy** (§7.7) — 0.15 m between the sim prior and the deploy prior,
   currently locked in by two tests.
5. **`τ_detect` and N undefined** — the confidence→staleness threshold has no precedent value.
6. **v4a root cause still open** (§4.4) — ten-minute code read, open since 2026-08-06.

### 20.3 Next three experiments

1. ~~**P0.2, condition A + C first, in BOTH modes.**~~ **DONE 2026-08-19 — FAILED** (§7.2
   OUTCOME), plus five mechanism follow-ups (§7.2b). Conditions B and D at full scale were never
   run, because the criterion said they follow only if C survives the oracle bar, and it did not.
   **The measurement that replaces this item is the posture-tolerance curve** named in §7.2b's
   OPEN: interpolate the left-arm hold posture from v3's measured centroid to a legal one with
   the motion profile held fixed, and find where performance breaks relative to the 0.9 envelope
   boundary. That answers §7.2's original objective — *how much* freedom the teacher tolerates —
   which the binary A-vs-C test never did. **Not yet authorised; no gate pre-registered for it.**
2. **P0.5 resolution study.** Six patch-divisible resolutions at fixed FOV; the decisive metric
   is the geometric localisation floor through the existing `backproject` → FK chain, which
   bounds any learned student from below.
3. **P0.6 frustum labeller** + the §7.7 prior-frame fix. Both are small, both are prerequisites
   for every label P1 will ever generate, and both are pure offline work.

### 20.4 What would cause us to abandon the recommended architecture

> **TRIGGERED, 2026-08-19.** The condition below was met exactly as written: C degraded to 0.409
> under ORACLE_ESTIMATE while A held 1.000. Naive Architecture B is abandoned. The mechanism
> (§7.2b) shows the shared-trunk coupling runs through left-arm *position*, which the fallback
> ladder below does not escape — D and C are also clamp-legal external owners and inherit the
> same posture problem.

**Abandon B if:** right-arm `success_at_3cm` degrades materially under P0.2 condition C
(scripted sweep) **in ORACLE_ESTIMATE mode** *while* condition A holds its baseline. Estimate
quality is held fixed across that comparison, so the degradation cannot be blamed on the camera
pointing away — it means v3's right-arm policy is coupled to its own left-arm output through
the shared trunk, not merely to the target estimate, and no amount of `left_last_action`
bookkeeping fixes a shared-trunk coupling. Fall back to D, then C, then A-only.

**Do NOT abandon B on a REAL_ESTIMATE collapse alone.** Under the normal estimator a scripted
sweep that never finds the target leaves the estimate pinned at the box-centre prior and the
right arm reaches that (§2.4, §7.2) — the failure is the sweep's, and it is precisely what P2
exists to fix. Rejecting the architecture on that row would discard it for the absence of the
component being built.

**Abandon the whole two-policy programme if:** P4 shows learned search failing to beat
Architecture A′ (native v3 pointing) at the "outside FOV" and "hidden" stages — the regimes
where A′ structurally cannot work. If learned search cannot win there, it has not earned its
complexity and the honest conclusion is that the frozen-teacher constraint, not the search
policy, is the thing to revisit (Architecture E).

**Abandon the frozen-teacher constraint if:** P0.5 shows the required resolution is affordable
but P4's empirical-error re-derivation (§11) shows the teacher's tolerance is insufficient for
*any* realistically achievable perception module. At that point retraining once — fixing both
the §4.4 action-space defect and the arm-authority split — is strictly better than continuing
to build around a teacher that cannot consume what we can build.

---

## Appendix — unresolved issues, collected

Named here so none of them hide inside a phase description.

| # | issue | where |
|---|---|---|
| 1 | P0.2 FAILED 2026-08-19; naive B abandoned; no architecture currently recommended | §7.2, §6, §20.4 |
| 1b | Posture-tolerance region unmeasured — no curve between v3's centroid and a legal posture | §7.2b |
| 1c | §4.4 now blocks the research architecture, not only deployment | §7.2b, §4.4 |
| 1b | ORACLE_ESTIMATE is itself mildly off-distribution in the staleness channel | §7.2 |
| 2 | Prior-frame discrepancy: 0.15 m, locked in by two passing tests | §7.7 |
| 3 | Three disagreeing FOV definitions | §7.6 |
| 4 | Resolution vs. throughput tension may have no comfortable answer | §7.5 |
| 5 | `τ_detect`, N, τ_lo, τ_hi all undefined | §8.3, §16.3, §16.5 |
| 6 | Observation history for search is unproven either way; ViA is counter-evidence | §9.1 |
| 7 | Search action representation (joint delta vs. Cartesian pose) undecided | §9.2 |
| 8 | Teacher envelope measured on the wrong error model | §2.7, §11 |
| 9 | Foliage targets fall outside the teacher's command box | §13 |
| 10 | v3's deployment defect unresolved; v4a's root cause undistinguished | §4.4 |
| 11 | DINOv2 weights licence unverified | §15.5 |
| 12 | ViA's single-frame result may not transfer to a narrow-FOV wrist camera | §9.1 |
