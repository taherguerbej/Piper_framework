# STEP 33 — FIND: the acquisition finding replicates at 3 seeds, and **every never-acquired target is kinematically pointable**. The 10 % is not the command box; it is the left arm retreating from a right-arm anchor parked on ITS side of the rig.

Read-only on the policy (`model_399.pt`). Six evals (2 variants × 3 seeds, both conditions),
one pure-kinematics script, no rollout in the reachability step. STEP 0 commits done first.

---

## 0. COMMITS (before anything ran)

| | hash | content |
|---|---|---|
| Phase 0 | `4782a2ace` | STEP32 artefacts: identity script, chain scripts, `p4_phase_c.py` (report path), `p4_pilot_ld1/{phasec configs+results, report, spotcheck PNGs}`, the old-label comparator dir, `.gitignore`, HANDOFF_STEP32. 37 files. **0 `.pt`, 0 `.npz`, 0 `datasets/`** (verified on the staged list). |
| V3.1 | `52ea60a2a` | `PERCEPTION_CONTROL_STRATEGY_V3` amendments (a)–(d) alone, so `3a38708d9` stays revertable as V3-as-proposed. |

Left untracked on purpose (not STEP32 artefacts): `p3_results/p4_smoke_p2/20260902_16{5058_phasereport,5123_phasespotcheck}`
(STEP23-era report/spot-check, ~500 KB), the 34 STEP29/30 per-launch dirs under `v5s_noise/`
(their `v5s_gate.json` are in `b09399bf5`'s aggregates), `/mnt/data/AIOS`, `/mnt/data/tmp`.

## 1. THE INSTRUMENT — an opt-in per-env dump, verified bit-identical

`eval_v5s.py --dump-per-env` (new, default off = strict no-op) writes `per_env_{static,moving}.npz`
per launch dir: `theta_deg` (T,N) at EVERY step incl. settle, `cmd_b` (T,N,3), `q_left`/`a_left`
(T,N,6), every-10th-step `q_left/q_right/optical pose/link6 pose`, `q_start`, `right_anchor_q`,
root pose, the sim's soft limits, and the injector's `_first_avail`. Pure reads, no RNG.

**Bit-identity assert (the standing rule):** seed 12345 re-run under the dump for both variants
reproduces `_diag_acq_V7c` (177/177 fields) and `_diag_acq_none` (137/137 fields) **exactly**.
Consistency assert: the injector's per-env first-available step equals the dumped geometry
(first dump step ≥ 29 with θ ≤ 52.640°, +1 for the injector's reset call) on **512/512 envs**.
Each rollout carries **three targets**: `right_ee_pose` resamples at dump steps 359 and 719.

## 2. STEP 1 — REPLICATION. STEP30's one-seed numbers are now results.

Never-acquired = no available estimate in the injector's sense (first frustum entry after the
30-step prior window); the same rule is applied to `none`'s geometry so the two are comparable.
First-acquisition steps are in the injector's index (STEP30's convention). n = 512 envs per cell.

### 2.1 STATIC (right arm holds its anchor)

| variant | seed | never-acquired | first-acq med / p90 (steps) | in_view (gate) | envs in_view < 0.1 | out-of-frustum AFTER acquisition |
|---|---|---|---|---|---|---|
| V7c | 12345 | **0.0918** | 169 / 311 | 0.7777 | 0.111 | 0.074 |
| V7c | 12346 | **0.1113** | 158 / 275 | 0.7823 | 0.123 | 0.046 |
| V7c | 12347 | **0.0957** | 159 / 264 | 0.7989 | 0.104 | 0.051 |
| none | 12345 | 0.0898 | 164 / 311 | 0.7786 | 0.106 | 0.074 |
| none | 12346 | 0.1094 | 155 / 276 | 0.7831 | 0.119 | 0.053 |
| none | 12347 | 0.0996 | 160 / 261 | 0.7973 | 0.113 | 0.047 |

**3-seed spans, static:** never-acquired **[0.092, 0.111]** V7c / [0.090, 0.109] privileged;
first acquisition median **[158, 169] steps = 5.3–5.6 s**, p90 **[264, 311] = 8.8–10.4 s**;
envs below 0.1 in-view [0.104, 0.123]; out-of-frustum after first acquisition [0.046, 0.074].
STEP30's 9.2 % / 169 / 311 sit inside every span. The injector makes no difference to
acquisition (V7c ≈ none on every row, as it must — the bearing is emitted either way).

### 2.2 MOVING (right arm slews between anchors)

| variant | never-acquired (3 seeds) | first-acq med (steps) | p90 | in_view |
|---|---|---|---|---|
| V7c | 0.0039 / 0.0137 / 0.0156 | 199 / 194 / 179 | 395 / 328 / 309 | 0.814 / 0.808 / 0.825 |
| none | 0.0039 / 0.0176 / 0.0137 | 199 / 192 / 175 | 433 / 329 / 302 | 0.808 / 0.813 / 0.833 |

Moving collapses never-acquired to **[0.4, 1.8] %** (STEP30's 0.4 % was the best seed). The
moving median first acquisition is LATER (175–199 vs 155–169 steps) — the swing is harder
when the target box's occupant is moving, but almost nothing stays lost.

### 2.3 Same envs, not same-rate noise

Static never-acquired envs: V7c 153/1536, none 153/1536, **143 common**. Moving: 17 and 18,
14 common; 8/18 of the moving never-envs are also static never-envs. The failure is a property
of the (start, anchor, target) draw, not of the noise stream.

## 3. STEP 2 — FK CROSS-CHECK. The script's FK equals the sim's to the sim's float32 floor.

URDF chain via `perception.fk.load_left_arm_joints` (left_base at y = +0.15), then
`combine_frame_transforms(link6, ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT)` mirrored in
float64 — the offsets are read by AST from `dual_piper_teacher_env_cfg.py`, not retyped. The sim's
soft limits from the dump equal `training_envelope('left')` (asserted, 1e-5).

| states | optical pos residual | optical rot residual | θ residual |
|---|---|---|---|
| **200 drawn** (seed 0) from 645,120 sub-sampled rollout states | **5.2e-6 m** = 4.6 float32 ulps of the WORLD coordinate | 1.7e-4° = **2.9e-6 rad** | 7.1e-4° |
| all 645,120 | 7.7e-6 m (p99 4.4e-6) | 2.2e-4° = 3.8e-6 rad | 5.6e-3° max, 5.1e-4° p99 |
| envs with \|origin\| < 3 m (n = 5,040) | **7.1e-7 m — passes 1e-6** | — | **4.0e-6 rad** on θ > 5° |

Honest reading of the 1e-6 bar: **position meets it where float32 can** (env origins reach
38.9 m, where one float32 ulp is 3.8e-6 m — the sim reports world coordinates, so the far
envs cannot agree closer than that, and they agree to 2 ulps). **Rotation does not literally
meet 1e-6 rad and cannot**: the FK's INPUT is the sim's float32 `joint_pos` (ulp 2.4e-7 rad
per joint, six joints = 1.4e-6 rad of unavoidable input quantisation) and the sim's quaternion
is float32-composed; 2.9e-6 rad is that floor. The verdict-relevant quantity, θ, agrees to
4e-6 rad near the origin and 1e-4 rad at 39 m (world-coordinate rounding over a 0.25 m ray) —
**five orders of magnitude below the 52.640° threshold**. The FK is not divergent.

Instrument note for later: `2·acos(|q₁·q₂|)` reads a 1e-6 quaternion-norm rounding as 0.2°;
use `2·atan2(|vec|, |w|)` on the relative quaternion. Caught here before it was reported.

## 4. STEP 2 — REACHABILITY. **100 % of targets pointable, margin ≥ 51.99°.**

Sampling, stated: **200,000 uniform draws** over the 6-D 0.9 envelope, per-joint bounds
(rad) j1 ±2.3562, j2 [0.157, 2.983], j3 [−2.8187, −0.1484], j4 ±1.5705, j5 ±1.098,
j6 ±1.8850 (the sim's `soft_joint_pos_limits`, = URDF × 0.9), numpy seed 0; then a batched
local search from each target's best draw (120 rounds × 8 candidates, σ 0.25 → 0.002 of the
half-range, clipped to the box). REACHABLE iff min θ < 52.640°.

| population (3 seeds, per (env, segment) target) | n | reachable | margin min | margin q05 / q50 / q95 |
|---|---|---|---|---|
| ALL targets | 4,608 | **4,608 (100 %)** | 51.99° | 52.51 / 52.59 / 52.63 |
| segments never in frustum, STATIC (V7c / none) | 604 / 600 | **100 %** | 52.27° | 52.51 / 52.59 / 52.62 |
| segments of never-acquired ENVS, static | 459 | 100 % | 52.35° | 52.52 / 52.59 / 52.63 |
| segments acquired, static (the control) | 4,004 | 100 % | 51.99° | 52.51 / 52.59 / 52.63 |
| never-acquired envs, static, by their 3 targets | 153 envs | all-3-unreachable **0**, some **0**, all-3-reachable **153** | | |

Sampled min θ median 0.66° → refined 0.053°: the camera can be pointed essentially exactly at
every target from inside the envelope. **Classifier check:** 0 / 16,709 acquired segments
classified unreachable. Robustness columns, all 100 %: link origins ≥ 0.02 m and ≥ 0.08 m
above the floor (`ANCHOR_MIN_LINK_Z`); left links 3–6 ≥ 0.12 m from the right arm at its
anchor (the collision-penalty threshold; 60k draws, no refinement). A **16³ grid of the whole
command box** classifies **0 / 4,096** points unreachable. Figures:
`find_step33/box_reachability.png` (no red crosses exist), `margin_hist.png`.

**So the unreachable fraction is 0.000 and the box-position analysis of §STEP2 is empty:
there is no corner, z-band or side to report.** The unfound segments are spread uniformly
across the box (mean normalised coords (0.45, 0.51, 0.48) vs (0.49, 0.49, 0.51) found;
unfound rate by x-quartile 0.150/0.145/0.119/0.103, y 0.130/0.121/0.123/0.147,
z 0.154/0.135/0.115/0.120; by segment 0.139/0.122/0.129).

## 5. STEP 2 — WHAT THE POLICY DID INSTEAD (never-acquired-but-reachable, static, pooled 3 seeds)

Post-settle fractions of steps; joints j1…j6. "pinned" = within 0.01 rad of a soft wall.

| group | n envs | \|a\| ≥ 0.99 | pinned on LOW wall | pinned on HIGH wall |
|---|---|---|---|---|
| **never-acquired** (V7c) | 153 | 0.008 **0.972 0.358 0.781 0.923** 0.000 | 0.008 **0.879 0.319 0.680 0.879** 0.000 | 0 0.001 0 0.014 0.009 0 |
| acquired (V7c) | 1,383 | 0.014 0.989 0.045 0.321 0.442 0.000 | 0.011 0.899 **0.001 0.284 0.068** 0.000 | 0 0 0.033 0.003 **0.301** 0 |
| never-acquired (none) | 153 | 0.007 0.969 0.354 0.791 0.930 0.000 | 0.007 0.886 0.314 0.685 0.882 0.000 | 0 0.002 0 0.018 0.010 0 |
| acquired (none) | 1,383 | 0.013 0.990 0.047 0.331 0.445 0.000 | 0.011 0.896 0.001 0.292 0.074 0.000 | 0 0 0.036 0.003 0.297 0 |

- **`left_joint2` is saturated on its LOW wall in BOTH groups (0.88–0.90)** — the standing
  suspect is real but is not what separates the two groups.
- What separates them: **j3, j4, j5 all driven to their LOW walls** (0.32 / 0.68 / 0.88 of
  steps vs 0.001 / 0.28 / 0.07 for acquired envs, where j5 sits on the HIGH wall 30 % of the
  time instead). End-of-rollout mean q: never **[−0.98, 0.19, −2.25, −1.47, −1.03, 0.20]**
  vs acquired [−1.32, 0.17, −0.73, −0.30, 0.34, 0.37]. **39 % of never-acquired envs finish
  in the exact j2–j5 LOW corner** (all four within 0.05 rad of the wall) vs 0.4 % of acquired.
- That corner is a FOLDED arm looking AWAY: at (j1 −1, j2–j5 low) the optical axis is
  (0.53, 0.83, 0.18) in the root frame — +y, i.e. away from the target box at y < 0.
- **θ the policy reached vs the kinematic minimum (≈ 0):** never-in-frustum segments reach a
  min θ of 55 / 87.5 / 129° (q05/50/95); found segments 0.3 / 5.3 / 40.9°. End of rollout the
  never envs sit at θ 58 / 116 / 137°. The gap is 55–129°, not a near miss.

## 6. WHY THOSE ENVS — the predictor is the RIGHT ARM'S ANCHOR, not the start pose or the target

Static, `none`, 1,536 envs. `q_start` is indistinguishable between groups (every joint's
mean within 0.09 rad; j4 = j6 = 0 in both by construction of `reset_joints_by_scale`).
θ at the first step > 90° for 72 % of never vs 61 % of acquired — weak. The strong one:

| right link6 y at the anchor (root frame; LEFT base is at y = +0.15) | n | never-acquired rate |
|---|---|---|
| y < −0.15 (right arm on its own side) | 754 | **0.007** |
| −0.15 ≤ y < 0 | 378 | 0.008 |
| 0 ≤ y < 0.15 | 196 | 0.138 |
| **y ≥ 0.15 (across the midline, on the LEFT arm's side)** | 208 | **0.567** |

| inter-arm link-origin min distance at START (FK of `q_start` vs the anchor) | n | never rate |
|---|---|---|
| < 0.12 m (inside the collision-penalty threshold) | 171 | **0.368** |
| 0.12–0.20 | 298 | 0.221 |
| 0.20–0.30 | 467 | 0.049 |
| 0.30–0.40 | 304 | 0.003 |
| > 0.40 | 296 | **0.000** |

Over the rollout the never envs' min inter-arm distance is 0.07 / 0.11 / 0.20 m (q10/50/90)
vs 0.13 / 0.24 / 0.42 for acquired. Mechanism, read off the numbers: the exogenous anchor
pool is drawn over the full 0.9 envelope and **screens ground clearance and self-collision
but never clearance against the other arm** (`dual_piper_right_exogenous_action.py`'s own
docstring says so; it is open item 2 of the standard checkpoint). When the anchor plants the
right arm across the midline, the −10/s collision penalty (threshold 0.12 m, sharpness 50)
drives the left arm into the folded corner facing away, and from there nothing in the
observation pulls it back: the bearing points behind the camera, j2–j5 are on their walls,
and the arm stays. **Moving rescues it (0.4–1.8 %) because the right arm leaves.**

**Retraction.** STEP30 §2 read the same 10 % as "kinematically or envelope-limited from that
anchor". That is wrong on the kinematics (§4: every target pointable with > 52° of margin)
and half-right on the anchor: the constraint is the RIGHT arm's anchor, acting through the
collision term, not the left arm's own envelope. The memory note carrying the old sentence
is updated.

## 7. STEP 3 — THE FORK, REPORTED

| branch | fraction (static, 3 seeds) | reading |
|---|---|---|
| **unreachable** (workspace-spec problem on the COMMAND BOX: shrink / shift) | **0.000** of 4,608 targets, 0 / 4,096 box-grid points | nothing to shrink or shift |
| **reachable-but-unfound** (policy problem) | **1.000** of the 153 never-acquired envs, 459/459 of their targets | the whole 10 % |

It is a policy problem — but §6 says which kind: not "the policy cannot find targets in a
region", rather "the policy retreats from a right-arm posture the anchor pool produces and
the deployment never will" (the deployed right arm is the reacher, working the box at
y ∈ [−0.30, −0.05]; it does not park across the midline). Two candidate responses, **not
decided here**: (i) a look-point PRIOR that pulls the camera back toward the box; (ii)
inter-arm screening of the exogenous anchor pool (open item 2) — which changes the training
disturbance, so it is a retrain trigger under V3 §5, not an eval-side fix. Note also that
(i) alone may fight the collision term in exactly the anchors that cause the loss.

**Look-point coverage (k = 3, 5, 8), coverage only.** Look-point = one fixed camera pose from
the envelope samples (ground-clear), greedy set cover; a target is covered when it is inside
that pose's 52.640° frustum. Result: **one pose covers everything.**

| target set | n | k = 1 | k = 3 | k = 5 | k = 8 |
|---|---|---|---|---|---|
| reachable-unfound segments, static | 656 | **656 (100 %)** | 656 | 656 | 656 |
| targets of never-acquired envs, static | 489 | 489 (100 %) | 489 | 489 | 489 |
| all targets | 4,608 | **4,608 (100 %)** | 4,608 | 4,608 | 4,608 |

The pose: q = [−1.464, 0.201, −0.247, −1.202, −0.780, −0.342], optical origin
(0.145, 0.158, 0.302) m, axis (0.724, −0.597, 0.346) in the root frame — from there the whole
box subtends < 46°. The "pointable cone" does not need tiling: the command box is smaller
than the frustum. A single prior bearing ("look at the box centre") is the k = 1 case.

## 8. WALL-CLOCK and operational notes

| step | time |
|---|---|
| STEP 0 commits | 2 min |
| six evals, sequential (`run_find_step33.sh`) | **4 min 25 s** (15:06:20 → 15:10:45, ~44 s each; physics-only, unaffected by the render power cap) |
| `find_reachability.py` | 166 s (first attempt OOM-killed at a 4608×200k float32 matrix — restructured to chunked minima) |
| session end to end | ~35 min incl. script writing |

RAM before launch: MemAvailable 7.4 GB, no other Isaac process; one eval at a time.

## 9. ARTEFACTS (uncommitted — nothing beyond STEP 0 was asked to be committed)

- `scripts/rsl_rl/eval_v5s.py` — `--dump-per-env` (opt-in, bit-identity verified).
- `scripts/rsl_rl/run_find_step33.sh` — the six-eval driver.
- `scripts/analysis/find_reachability.py` — the pure-kinematics script (FK cross-check,
  reachability, saturation, box, look-points, figures).
- `p3_results/v5s_noise/find_{V7c,none}_seed{12345,12346,12347}/` — `v5s_gate.json`, `log.txt`
  (ignored), `per_env_{static,moving}.npz` (26 MB each, `*.npz` ignored, regenerable in 45 s).
- `p3_results/v5s_noise/find_step33/` — `find_summary.json`, `acquisition_per_env.csv` (6,144
  rows: target ×3, start config, anchor, first-acq, in-view, per segment),
  `reachability_per_target.csv` (18,432 rows), three PNGs, `log.txt`; `phase6_find.log`.

NOT done, per scope: any policy change, look-point mechanism, command-box change, anchor
screening, Phase 1 harness.
