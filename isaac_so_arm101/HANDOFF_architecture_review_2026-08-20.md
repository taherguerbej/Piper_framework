# Handoff — teacher/student architecture review after P0.2, 2026-08-20

**Status:** Architectural opinion only. **Nothing was trained, no GPU experiment was run, no
repository file was modified.** `TEACHER_STUDENT_STRATEGY_V2.md` is untouched. Every number below
was derived from artifacts that already existed on disk (`p02_results/`, `logs/rsl_rl/`, the frozen
checkpoints, the env configs) using read-only analysis on CPU.

**Scope:** simulation and training-config analysis. No hardware, ROS, CAN or ZED. The deployment
chain was read (`oscbf/dual_arm/dual_policy_deploy.py`) but not executed.

**Inputs read:** `TEACHER_STUDENT_STRATEGY_V2.md` (all 1580 lines),
`HANDOFF_P02_frozen_teacher_2026-08-19.md`, all six `p02_results/*summary*.txt` and the leftstate
CSVs, `dual_piper_teacher_env_cfg.py`, `dual_piper_teacher_joint_pos_env_cfg.py`,
`training/mdp/dual_piper_teacher_obs.py`, `dual_piper_delta_v4a_env_cfg.py`,
`V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md`, `tasks/reach/**`,
`oscbf/dual_arm/dual_policy_deploy.py`, `perception/`, and the tensorboard event files for v3, v4a
and `piper_reach`.

---

## 1. Bottom line

**Five new findings change the shape of the decision.** All five come from data that was already
collected; none required a new run.

1. The P0.2 "coupling" is a **degenerate/absorbed-constant input**, not inter-arm coordination.
   Five of six left joints spent 90–98% of their occupancy in a single histogram bin during v3
   training.
2. v3's right arm is a **servo on one 3-vector**: `est_ee_to_target` carries **90.2%** of the frozen
   policy's layer-0 weight energy; all 25 left-derived dims carry **4.5%**; `inter_arm_min_distance`
   carries **0.2%**.
3. The pinned posture is a **zero-cost attractor** in v3's reward set, because v3 has no
   `action_l2` term. This makes the §7.2b posture finding and the §4.4 action defect **one defect**.
4. **The v4a post-mortem is resolved, both candidates settled, zero compute.** The porting-bug
   hypothesis is **FALSE** (code read). The real cause is an **exploration wall** created by a
   zero-gradient pointing reward plus a delta action space that cannot traverse the reset offset.
5. **`tasks/reach/` contains an in-repo existence proof** that the action defect needs exactly one
   reward term: a trained 25-D → 6-D Piper reach policy with the *same* action parameterization as
   v3 plus `action_l2` at −0.01 runs at RMS |a| = **0.74/joint** and reaches **1.6 cm**.

**Recommendation:** stop treating frozen v3 as the deployed controller. Go modular — perception,
search and reaching as three separate students. Keep v3 as the A′ baseline, the interface
definition, and the P0.2 harness. **Do not distill it.** Minimum next experiment is a ~10-minute
behaviour-cloning probe (§8) that kills the reaching-student idea cheaply if it is wrong.

---

## 2. Finding 1 — the coupling is an absorbed constant, not coordination

`p02_results/p02_leftstate_seed0.csv.leftstate.csv` already contained 20-bin occupancy histograms.
They were computed for the A-vs-C overlap statistic and never read out per-joint. Condition A
(native v3):

| joint | top-bin mass | mass in top 2 bins | reading |
|---|---|---|---|
| left_j1 | 0.53 | 0.88 | genuinely spread — the camera-yaw joint |
| left_j2 | **0.98** | 0.98 | pinned |
| left_j3 | **0.96** | 0.97 | pinned |
| left_j4 | 0.63 | 0.90 | pinned (top-2) |
| left_j5 | **0.91** | 0.95 | pinned |
| left_j6 | **0.94** | 0.95 | pinned |

Bins are 5% of range each. Five of six left joints put 90–98% of their probability mass in one bin,
against a hard stop.

**Consequence.** During v3 training, `left_joint_pos_rel` dims 1–5 were effectively *constant*
inputs. A constant input to an MLP is absorbed into an effective bias. Moving those dims to
mid-range shifts the pre-activation of every hidden unit simultaneously — which is precisely the
observed collapse, and precisely why it is **flat across a 3.3× amplitude range** (the amplitude
never mattered; the offset did).

**Why this matters architecturally.** This is not a shared trunk carrying inter-arm coordination.
It is a degenerate input the network overfit to a constant. **You cannot lose coordination that was
never encoded.** Every argument about "preserving v3's useful coordination" has to survive this
observation, and it does not.

Note the `q_min`/`q_max` columns show A's *support* spans 0.9–2.4 rad on those joints — the tails
are wide. It is the **mass** that is degenerate, not the support. Stated correctly: heavily
concentrated at the stop with transient excursions, not literally constant.

---

## 3. Finding 2 — v3's right arm is a servo on `est_ee_to_target`

Column norms of `actor.0.weight` (shape (256, 51)) from the frozen checkpoint, grouped by
observation term:

| group | dims | L2 col-norm | per-dim | % of layer-0 energy |
|---|---|---|---|---|
| `left_joint_pos_rel` | 6 | 3.584 | 1.463 | 1.1% |
| `left_joint_vel_rel` | 6 | 3.601 | 1.470 | 1.1% |
| `left_last_action` | 6 | 3.329 | 1.359 | 0.9% |
| `right_joint_pos_rel` | 6 | 4.159 | 1.698 | 1.4% |
| `right_joint_vel_rel` | 6 | 4.049 | 1.653 | 1.4% |
| `right_last_action` | 6 | 3.553 | 1.450 | 1.1% |
| `estimated_target_position` | 3 | 3.319 | 1.916 | 0.9% |
| **`est_ee_to_target`** | 3 | **32.895** | **18.992** | **90.2%** |
| `estimate_staleness` | 1 | 2.160 | 2.160 | 0.4% |
| `inter_arm_min_distance` | 1 | 1.472 | 1.472 | **0.2%** |
| `left_camera_frame_pose` | 7 | 4.130 | 1.561 | 1.4% |

Aggregates: **all left-derived dims (18 proprio + 7 camera pose) = 4.5%**; right proprio (18) =
3.9%; task/estimate (8) = 91.6%.

**CAVEAT, load-bearing — do not over-read this.** Column norms measure weight magnitude, **not**
functional sensitivity, because inputs have different scales. `est_ee_to_target` is metres
(~0.1–0.4 typical); joint positions are radians (~1–3). Per unit of *input variation* the small-scale
input's weights are inflated. Concretely: the C-vs-A perturbation in `left_joint_pos_rel` was
obs_l2 3.42 over 6 dims ≈ 1.4 rad/dim, so its effective effect is ≈ 1.46 × 1.4 ≈ 2.0 — the same
order as `est_ee_to_target`'s ≈ 19 × 0.15 ≈ 2.85. **This table does not contradict P0.2 and must not
be cited as showing left dims are ignorable.** P0.2 already proved they are not.

**What it does establish** is the *functional shape*: v3's reach is overwhelmingly a servo law on
the EE→target vector, and that vector is fully available in a right-arm-only observation.

**Second reading, independent of the scale caveat:** `inter_arm_min_distance` is 0.2% of input
energy, and P0.2's O decomposition put it at 0.9% of the gap, with right-arm deflection *lower*
under the sweep (0.276 vs 0.751 rad). **v3's inter-arm coordination lives in the left arm's policy,
not the right's.** The right arm never learned to avoid anything; the left arm learned to stay out
of the way.

---

## 4. Finding 3 — the pinned posture is a zero-cost attractor (§4.4 and §7.2b are one defect)

v3's reward set (`dual_piper_teacher_env_cfg.py:224-282`) contains `action_rate_l2` (−0.001) and
`left/right_joint_vel_l2` (−0.0005 each). **It contains no `action_l2`.** Nothing penalises action
*magnitude*.

Once a joint is parked against a hard stop:

- `joint_vel` = 0 → `joint_vel_l2` contributes **0**
- the action is constant → `action_rate_l2` contributes **0**
- there is no position-envelope term at all (§4.4: the 0.9 envelope was "read by no reward,
  termination or observation")

**Pegging a joint costs literally nothing.** For the five DOF the weight-0.15 pointing reward does
not need, parking on a hard stop is reward-**optimal**, not merely tolerated. With
`q_des = Q_DEFAULT + 0.5·a` and no clip anywhere, |a| ≈ 11 is simply how the policy expresses
"peg it".

Measured from the v3 tensorboard, using `Episode_Reward/<t> = |w| · mean(term_value)` (the `dt` and
`n_steps` factors cancel against IsaacLab's `/max_episode_length_s` normalisation; cross-checked
against the position-tracking term, which recovers a mean tanh-value of 0.907 at the known 1.5 cm
error — the model is validated):

- v3 `action_rate_l2` = −0.05148 ⇒ mean Σⱼ(aₜ−aₜ₋₁)² = 51.48 over 12 joints ⇒
  **RMS per-step action delta = 2.07 per joint, on a nominal ±1 space.**

So the §7.2b posture finding ("v3 parks left joints 2–6 against their hard stops") and the §4.4
defect ("|a| = 10–12 with nothing clipping it") are **not two problems. They are one missing reward
term.** This closes appendix item 1c as a mechanism, not just an association.

---

## 5. Finding 4 — the v4a post-mortem is RESOLVED, both candidates, zero compute

`V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md` left two undistinguished causes. §4.4 called the first
"a ten-minute code read … the single highest-value-per-minute item in the repo", open since
2026-08-06. Both are now settled.

### 5.1 Candidate 1 — porting bug — **FALSE**

`dual_piper_delta_v4a_env_cfg.py` was read line by line. `DualPiperDeltaV4aEnvCfg.__post_init__`
modifies: the robot cfg, the command body name, the three tracking-reward body names, the collision
term's asset cfgs, the two action terms, four new limit rewards, `left/right_joint_vel_l2` weights,
the metrics obs group, and the timing. **It never touches `left_camera_pointing`** — not its weight,
not its params, not its shape. The reward is inherited from `DualPiperTeacherEnvCfg` unmodified.
The porting-bug hypothesis is dead.

### 5.2 Candidate 2 — the real cause is an **exploration wall**, not "physically harder"

`training/mdp/dual_piper_teacher_obs.py:397`:

```python
reward = (cos_angle - cos_half_fov).clamp(min=0.0) / denom
```

**Exactly zero gradient outside the 55° cone.** There is no shaping whatsoever guiding the camera
toward the target from outside.

Now the exploration arithmetic. v4a's `DELTA_SCALE_RAD = 0.005` with a 27 s episode at 30 Hz = 810
steps. At initialisation the policy mean is ~0 and `init_noise_std = 1.0`, so left_joint1 performs a
random walk with displacement std `0.005 · √810 · 1.0 ≈ **0.14 rad per episode**`. The reset
randomisation offsets `left_joint1` by up to **±0.6 rad**. The cone is therefore **~4σ away in
exploration space.**

By contrast v3's absolute action space (`q_des = Q_DEFAULT + 0.5·a`) moved ±0.5 rad in **one step** —
roughly **100× more exploration reach per step**. That is why v3 broke through around iteration
100–300 and v4a never did.

Corroborating curves (both runs, matched iterations):

| metric | v3 | v4a |
|---|---|---|
| `left_camera_pointing` @it300 / @it1499 | 0.0902 / **0.1106** | 0.0096 / **0.0082** |
| `stale_fraction` @it0 / @it300 / @it1499 | 0.889 / 0.049 / **0.032** | 0.931 / 0.863 / **0.880** |
| `mean_noise_std` @it0 → @it1499 | 1.00 → **1.34 (grew)** | 1.00 → **0.925 (decayed)** |
| `mean_abs_action` | n/a | **0.81 → 0.85, against its clip of 1.0** |
| `mean_staleness_steps` @it1499 | — | **138.8** (cap is 30 → obs pinned at 1.0) |

v4a was **saturating its action bound from iteration ~10 and shrinking its exploration** from ~it50
onward. Note both runs start at stale_fraction ≈ 0.89–0.93 and pointing ≈ 0.0001 — the difference is
entirely in whether the cone was ever discovered.

### 5.3 The consequence that matters for future work

**The same zero-gradient cone will break a learned search policy in P2**, and a search policy is
*more* exposed to it than v3 was, because P2 is explicitly meant to run rate-limited and
deployment-legal. **The pointing reward must be densified before P2 is designed** — a monotone term
in `cos_angle` outside the cone, with the current sharp cone term kept as the bonus. Small change,
large blast radius, currently scheduled to be rediscovered the expensive way.

---

## 6. Finding 5 — `tasks/reach/` holds the existence proof for the action fix

This is what the "also investigate the existing reach policy" instruction turned up, and it is the
most immediately useful item in this handoff.

`logs/rsl_rl/piper_reach/2026-06-25_13-03-02/exported/policy.pt` is a **25-D observation → 6-D
action** trained single-arm Piper reach policy. Verified by loading the checkpoint:
`actor.0.weight` is (64, 25), `actor.4.weight` is (6, 64).

Its observation, confirmed against the run's own archived `params/env.yaml`:
`joint_pos_rel(6) + joint_vel_rel(6) + generated_commands(7) + last_action(6) = 25`.
**That is exactly the shape of the proposed right-arm reaching student.**

Side-by-side with v3:

| | v3 teacher (right arm) | `piper_reach` |
|---|---|---|
| action term | `JointPositionAction`, scale 0.25, `use_default_offset=True`, `clip: null` | **same family**, scale 0.5, `use_default_offset=True`, `clip: null` |
| **`action_l2` penalty** | **absent** | **present, weight −0.01** |
| `action_rate` | −0.001 | −0.001 (curriculum → −0.005 @4500) |
| resulting magnitude | \|a\| = 10–12, max 16.697; RMS per-step Δ = 2.07/joint | **RMS \|a\| = 0.740/joint** |
| final position error | 1.50 cm | **1.60 cm** |
| iterations to converge | 1500 | **550** |

Derivation of the 0.740: `Episode_Reward/action_l2` = −0.03288 with |w| = 0.01 ⇒ mean Σⱼaⱼ² = 3.288
over 6 joints ⇒ RMS |a| per joint = √(3.288/6) = 0.740. Cross-check on the same run: the
position-tracking term recovers a mean tanh-value of 0.904, consistent with the logged 1.6 cm error
at std 0.5 — the normalisation model is validated on both runs independently.

**One reward term is the difference between |a| = 11 and |a| = 0.74, at the same reach accuracy, in
the same action parameterization.**

**Therefore: v4a's entire delta-action + rate-clamp redesign was an over-correction.** It bought the
exploration wall of §5 in exchange for solving a problem that a one-line `action_l2` term already
solves in this repo. v4a's *penalty* terms (`joint_pos_limits` −2.0, `joint_vel_limits` soft_ratio
0.1) were never implicated in its failure and are worth keeping; its *action space* is what to drop.

### 6.1 Reuse caveats — take the config pattern, not the weights

- **60 Hz** (`decimation = 1`, `sim.dt = 1/60`) vs the teacher's **30 Hz** (`decimation = 2`).
- Target box is tiny and in a **different frame**: x∈[0.30,0.40], **y∈[0.10,0.15], z fixed at 0.30**,
  vs the teacher's right-arm box x∈[0.25,0.40], y∈[−0.30,−0.05], z∈[0.25,0.45]. It is effectively a
  near-fixed-point reacher, not a target-conditioned one.
- `pitch=(90.0, 90.0)` at `piper_reach_env_cfg.py:84` is **degrees in a radians field**. Both ends
  are equal so it is a constant (90 rad ≡ 2.04 rad mod 2π) and harmless in effect, but it is wrong
  and should be fixed before reuse.
- Single arm at the origin, with a `SeattleLabTable` in the scene the dual rig does not have.
- It tracks **orientation** (`end_effector_orientation_tracking`, −0.1); v3's right arm is
  position-only.

---

## 7. The architecture verdict

### 7.1 The real problem with frozen v3

Not that it is coupled. That it is **degenerate**: it solved a 12-DoF problem using ~7 of them and
pinned the rest against the joint limits because nothing charged it for that. One defect, four
symptoms:

- left arm has one usable DOF (j1) → it cannot search, only pan
- its posture is 0.09–0.17 rad outside the 0.9 OSCBF envelope → its own working configuration is
  deployment-illegal
- its action magnitude is 10–12× nominal → OSCBF strips ~97% on hardware, relay limit cycle
- its left proprioception is a near-constant → any legal external owner is OOD

**None of these are the reach function**, which is fine (1.5 cm, 90% of its input weight on a clean
3-vector).

### 7.2 Per-architecture assessment

| | feasibility | research value | impl cost | compute | sim2real risk | depends on defect | uses P0.2 work | deploy quality | keeps research question |
|---|---|---|---|---|---|---|---|---|---|
| **E — modular students** | high | **high** | high | **low** | **low** | **none** | harness + all mechanism results | **high** | **yes, sharpened** |
| **A — perception + frozen v3** | **high** | low (no search) | **low** | low | med | total | fully | med, sim-only | no (drops search) |
| **C′ — retrain dual teacher once** | med | med | med | low | med | none | partial | med | yes |
| **B-constrained** | med | low | med | low | **very high** | total | fully | **unusable** | nominally |
| **D / C — handoff variants** | low | low | high | low | high | total | partial | low | no |

**Architecture A.** Keep it, do not promote it. Its jobs are the mandatory A′ baseline, the clean
isolation rig for perception error, and the proof the estimate→reach interface closes. It delivers
no active search, and v3's "search" is a hardcoded box-centre prior over a 0.15 × 0.25 × 0.20 m box
(§2.4) — for the foliage endgame that is not weak search, it is *no* search.

**Architecture B (constrained).** Condition E shows it works in sim (0.997). But "constrained" means
concretely: hold left j2–j6 within ~0.04 of their hard stops, outside the 0.9 envelope, with only j1
free; E needed hard-limit clamping and no rate limit to get there, because at 0.15 rad/s
`left_joint6` alone needs ~14 s of a 20 s episode. That is **a one-DOF pan executing in a posture the
deployment filter is contractually obliged to fight.** Drop it — not because it fails, but because
succeeding at it buys nothing you want.

**Architecture C.** Hands v3 a left-arm posture chosen by someone else at the moment the reach
begins, and posture is now known to be *the* sensitive channel. Inherits B's whole problem plus a
transient. Dead.

**Architecture D.** Always a modifier on B, and inherits B's posture problem (§20.4 says so). But
**keep HOLD as a mechanism** independent of architecture: it is the only thing preventing the
fabricated-prior reach (§2.4) and it makes "search succeeded" and "reach succeeded" separately
measurable, which P3/P6 need anyway. Keep the flag, discard the architecture.

### 7.3 Why modular (E) — the argument is empirical, not aesthetic

**v4a's failure is the argument.** It failed because search and reach were being learned *jointly*,
and the search failure made the reach reward uninformative (`stale_fraction` 0.88 for 1500
iterations), so neither could be diagnosed from the other. The post-mortem says "one failure
explaining every symptom" — and then could not attribute it for two weeks. With three separable
modules that run fails in the search module alone, in an hour, with the reach module already
known-good.

On the §6 research-design axes: interpretability, debugging, failure attribution and independent
replaceability all follow directly. Sim-to-real improves because each module gets its own deployment
contract instead of one 51-D contract that must be right all at once. Data generation improves
because the reaching student's data does not depend on the searcher existing.

**Honest cost: novelty.** "Three students" is a more conventional story than "one frozen teacher
tolerates a learned searcher." But the frozen-teacher story is already dead as stated. "We measured
*why* a frozen multi-arm teacher cannot be partially replaced, found it was a degenerate-input
artifact of an unpenalised action space, and decomposed it" is a better paper than the one that was
planned. The negative result is the contribution; modularity is what you do after it.

### 7.4 Compute is not the constraint — this was never true

v4a: 1500 iterations, 4096 envs, **~25 min wall time**. `piper_reach`: 550 iterations. v3: 1500
iterations. Retraining in this repo is a sub-hour operation. The cost of "retrain" was never compute
— it was **failed attempts**, and §5 has now diagnosed why the one failure failed.

---

## 8. Right-arm reaching student — detailed assessment

**Technically sound.** §6 is the existence proof: a 25-D → 6-D Piper reacher already exists, trained,
in this repo, at 1.6 cm.

**Removes the coupling by construction, not by hope.** If the student never receives left-arm dims,
there is no channel through which left posture can shift its output. §2 says nothing is lost: those
dims were constants.

**Preserves the useful behaviour.** The useful part is the servo on `est_ee_to_target`, fully
available in 25-D. What it does *not* preserve is collision avoidance — but §3 shows the right arm
never had any. That was the left arm's job, and at deployment it is OSCBF's job. A responsibility
that was implicit becomes explicit.

### 8.1 How should v3 supervise it? — **It should not.**

**Do not distill v3's actions.** Distillation reproduces the action distribution, and the action
distribution *is* the defect — it would clone |a| = 11 into a fresh network and re-import the exact
hardware failure being escaped. Trajectory imitation has the same problem one level up: v3's
trajectories are generated by a policy pinned against joint stops. Target-conditioned demonstrations
are the least-bad distillation variant and still inherit the action scale.

More fundamentally: **reaching to a 3-D point with a 6-DoF arm is an easy RL problem and this repo
has solved it twice** (v3's right arm 1.5 cm; `piper_reach` 1.6 cm in 550 iterations). Distillation
compresses behaviour you cannot easily re-derive. This is trivially re-derivable. **Train it fresh
with PPO.**

**So the teacher/demonstrator distinction resolves harder than posed:** v3 is not even a good
demonstrator. Its remaining value is (1) the A′ baseline, (2) the 51-D interface definition that
`dual_policy_deploy.py:311-326` already mirrors, (3) the P0.2 harness with its validated
intervention seam, (4) sim-validated proof that estimate→reach closes. **Supervision is not on the
list. Use v3 to measure, never to supervise.**

### 8.2 Risks of removing left-arm observations

1. **Collision avoidance becomes unowned in sim.** Real. Mitigation: keep
   `inter_arm_collision_penalty` in the reaching student's *reward* even though
   `inter_arm_min_distance` is not in its *observation* — reward can be privileged, observation
   cannot. Same pattern §2.5 already uses. Plus a curriculum over left-arm poses.
2. **Viewpoint-correlated estimate bias.** If camera-arm motion changes the estimate's *bias*
   (§2.7 OPEN), the reaching student sees a target that jitters with left-arm motion it cannot
   observe. Genuine, and it is P4's problem under **every** architecture — not caused by removing
   left observations.
3. **Loss of a "wait" signal.** Already absent in v3 (§3 problem #3). Not a regression; an
   opportunity, since `estimate_staleness` is in the 25-D set and can be given a reward meaning it
   currently lacks.

---

## 9. Minimum next experiment — the 25-D behaviour-cloning probe

One question: *can v3's right-arm action be reproduced from right/task information alone?* If no,
the reaching student is dead and you have spent ten minutes. If yes, the coupling is confirmed
removable and you proceed to fresh RL.

- **Step 1 (one harness run, ~95 s).** Add a trace-dump flag to
  `scripts/rsl_rl/eval_frozen_teacher_compat.py`; run condition A, `--oracle_estimate`, 128 envs ×
  3 episodes. Dump `(obs[51], action[12])` per step → ~230k samples. *(The existing CSVs are
  aggregate summaries only — they contain `obs_l2_*` group divergences, not raw traces. This flag
  does not exist yet.)*
- **Step 2 (CPU, minutes).** Fit an MLP `[256,128]` ELU on dims **{18:42}** —
  `right_joint_pos_rel`, `right_joint_vel_rel`, `right_last_action`, `estimated_target_position`,
  `est_ee_to_target`, `estimate_staleness` — predicting `a[6:12]`. Hold out whole episodes.
- **Step 3 (two harness runs, ~3 min).** Substitute the student for v3's right-arm output through
  the mirror of the already-validated external-override seam (condition R validated the left-arm
  path to 1.2e-9; the right-arm mirror does not exist yet). Evaluate on conditions **A** and **C**.

**Pre-register these bars before looking at any number:**

| metric | bar | what failing it means |
|---|---|---|
| open-loop R² on `a[6:12]` | **≥ 0.95** | left dims carry real functional information → the student idea dies here |
| student on A, `success_at_3cm` | **≥ 0.80 × v3 on A** | the fit does not survive closed-loop |
| student on C ÷ student on A | **≥ 0.95** | something leaks through physics the observation split did not capture |

Total cost: **~10 minutes of GPU across three short runs.** The third row is the payoff — it is the
direct, non-tautological measurement that the P0.2 collapse is *removable by observation design*,
converting the negative result into a constructive one.

**Caveat, state it up front so it is not discovered later:** this probe tests fittability on v3's own
state and target distribution. It does **not** show a fresh-RL student would be good, and **the BC
student must never be deployed** — it would inherit |a| ≈ 11. It is a killer test, not a product.

### 9.1 What NOT to run

- **The posture-tolerance curve** (§7.2b OPEN, promoted in §20.3 as the replacement next
  experiment). It measures how much posture freedom frozen v3 tolerates. That number only matters if
  frozen v3 stays the deployed controller. It is a well-designed experiment answering a question
  that should stop being asked.
- **Conditions B and D at full scale.**
- **P0.3.**

All three measure properties of architectures recommended for abandonment.

---

## 10. Recommended roadmap

### Now — free, no compute, no training

1. **Run the BC probe (§9).** It is the gate.
2. **Record the v4a closure (§5):** porting bug falsified by code read; real cause is the
   zero-gradient cone plus a delta action space that cannot traverse the reset offset. §4.4's
   "highest-value-per-minute item" is resolved. Appendix item 10 can be closed.
3. **Densify the pointing reward before P2 is designed (§5.3).** A monotone term in `cos_angle`
   outside the cone, current sharp cone term kept as the bonus.

### Next — if the probe passes

4. **Reaching student (v5-right).** 25-D → 6-D, PPO, trained in the teacher env against the
   estimate. Reward = v3's three-tanh funnel + `inter_arm_collision_penalty` as a **privileged**
   term + **`action_l2` at −0.01** (the `piper_reach` value, empirically validated) +
   `joint_pos_limits` against the 0.9 envelope (v4a's term at −2.0; never implicated in v4a's
   failure).
   **Keep v3's absolute `JointPositionAction` semantics. Do NOT adopt v4a's delta action space.**
   Reuse `training/mdp/dual_piper_v4a_metrics.py` to **log** `frac_steps_over_015_rad_s` and
   envelope excess as acceptance metrics rather than enforcing them as training constraints —
   *measure* clamp-legality, do not *train inside* a clamp.
   Exit bar: ≤ 2 cm mean error, RMS |a| ≤ 1.0, `frac_steps_over_015_rad_s` ≤ 0.05.
5. **P1 perception student, in parallel from today.** Its contract (`point_cam` + `confidence` →
   estimate + staleness) is byte-identical under A, B, C, D and E. Nothing in this decision touches
   it. **Re-scope the §7 gate:** P1's real prerequisites are **P0.5 (resolution) and P0.6 (frustum
   labeller)** — those determine label geometry and the error floor. P0.2/P0.3/P0.4 gate the
   *teacher* architecture and have no bearing on P1.
   Existing assets: `tasks/reach/agents/rgbd_actor_critic.py` (rsl_rl ActorCritic subclass routing an
   image obs group through a CNN) and `tasks/reach/mdp/visual_obs.py::target_in_camera` (analytic
   orange-sphere detector) — the latter is both a label generator and a strong non-learned baseline.
6. **P2 search student**, trained against a fixed, known-good reaching student and a fixed perception
   module, with the densified pointing reward. A failure here is then attributable to search alone —
   the thing v4a could not do.

### Preserved from v3, explicitly

The A′ baseline; the 51-D interface definition mirrored by `dual_policy_deploy.py`; the P0.2 harness
and its validated intervention seam; every mechanism result in `p02_results/`. None of it is wasted —
the harness in particular is what makes step 3 of the probe a three-minute job instead of a week.

### The pushback to hold onto

The temptation will be to keep v3 as a demonstrator "since we have it". Its actions are 10× out of
bounds and its posture is envelope-illegal. **Every path that touches those actions re-imports the
defect.**

---

## 11. Open decisions — yours, not mine

1. **Does the modular decomposition replace the frozen-teacher programme, or sit alongside it?**
   This handoff argues replace. Nothing in `TEACHER_STUDENT_STRATEGY_V2.md` has been edited to
   reflect that; §6 still reads "there is currently no recommended architecture."
2. **Is the BC probe authorised?** It needs two small pieces of code that do not exist: a trace-dump
   flag on the harness, and the right-arm mirror of the external-override seam.
3. **Does the pointing-reward densification happen before or as part of P2?** It changes a reward
   term v3 was trained with, so any v3 re-evaluation after that change is no longer comparable to
   the archived P0.2 rows unless the change is kept behind a flag.
4. **Should §7's "no P1 until P0.1–P0.7 pass" gate be re-scoped to P0.5 + P0.6?** §10 item 5 argues
   yes. Not edited.
5. **Untouched and still open:** appendix items 2–9, 11, 12 (prior-frame discrepancy, FOV
   definitions, resolution/throughput, τ_detect and friends, observation history for search, search
   action representation, teacher envelope error model, foliage targets outside the command box,
   DINOv2 licence, ViA transfer).

---

## 12. Reproducing the new numbers

All read-only, all CPU, all seconds. From `/mnt/data/isaac_so_arm101`, always with
`env -u PYTHONPATH` (ROS's PYTHONPATH breaks the venv).

**Finding 1 — occupancy histograms:**
```bash
env -u PYTHONPATH .venv/bin/python -c "
import csv
for r in csv.DictReader(open('p02_results/p02_leftstate_seed0.csv.leftstate.csv')):
    h=[float(r[f'hist_bin_{i:02d}']) for i in range(20)]
    print(r['condition'][:1], r['joint'], f'top={max(h):.2f} top2={sorted(h)[-1]+sorted(h)[-2]:.2f}')"
```

**Finding 2 — layer-0 weight energy:**
```bash
env -u PYTHONPATH .venv/bin/python -c "
import torch
W=torch.jit.load('logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/exported/policy.pt',
                 map_location='cpu').state_dict()['actor.0.weight']
cn=W.norm(dim=0); tot=(cn**2).sum()
for n,a,b in [('left_pos',0,6),('left_vel',6,12),('left_act',12,18),('right_pos',18,24),
              ('right_vel',24,30),('right_act',30,36),('est_pos',36,39),('est_ee_to_target',39,42),
              ('staleness',42,43),('inter_arm',43,44),('cam_pose',44,51)]:
    print(f'{n:18s} {100*(cn[a:b]**2).sum()/tot:6.1f}%')"
```

**Findings 3 & 5 — action magnitudes** (`Episode_Reward/<t> = |w| · mean(term_value)`; the `dt` and
`n_steps` factors cancel against IsaacLab's `/max_episode_length_s`; validated on both runs via the
position-tracking cross-check):
```bash
env -u PYTHONPATH .venv/bin/python -c "
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob
def last(run,tag):
    e=EventAccumulator(glob.glob(run+'/events*')[0]); e.Reload(); return e.Scalars(tag)[-1].value
a=abs(last('logs/rsl_rl/piper_reach/2026-06-25_13-03-02','Episode_Reward/action_l2'))/0.01
print('piper_reach RMS|a|/joint  =', round((a/6)**0.5,3))
d=abs(last('logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50','Episode_Reward/action_rate_l2'))/0.001
print('v3 RMS per-step delta/joint =', round((d/12)**0.5,3))"
```

**Finding 4 — v4a vs v3 curves:** same `EventAccumulator` pattern over
`logs/rsl_rl/dual_piper_reach_delta_v4a/2026-08-06_11-43-57` and the v3 run, tags
`Episode_Reward/left_camera_pointing`, `Metrics/reach_est/stale_fraction`, `Policy/mean_noise_std`,
`Metrics/v4a/mean_abs_action`.

**Checkpoint shapes:**
```bash
env -u PYTHONPATH .venv/bin/python -c "
import torch
for p in ['logs/rsl_rl/piper_reach/2026-06-25_13-03-02/exported/policy.pt',
          'logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/exported/policy.pt']:
    sd=torch.jit.load(p,map_location='cpu').state_dict()
    print(p.split('/')[2], tuple(sd['actor.0.weight'].shape), '->', tuple(sd['actor.4.weight'].shape))"
```

---

## 13. Repository state

**Nothing was modified.** Git HEAD is `c2f3e1e5e`; the uncommitted files listed in
`HANDOFF_P02_frozen_teacher_2026-08-19.md` §4.6 remain uncommitted and unchanged. This handoff is
the only file added.
