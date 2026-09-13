# STEP 47 — The student's false claims are the KEYPOINT, not the depth route, and the mask-aware fix cannot reach 0.98 — STOP on AP-0c. J6 is pure roll plus an 84 mm lateral lever, worth nothing kinematically and a great deal dynamically. The task-space OSC holds range (1.2–4.8 % vs the joint-space version's 6.6–8.8 %) and cannot point inside v5-S's realised envelope. The hand-off back to v5-S FAILS in both J6 configurations.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student
`phaseC_seed20260902_selected.pt`, everything on `freeze/sim-v1`. The STEP46 retrained checkpoint remains a
CANDIDATE and is adopted nowhere. Nothing committed. Read STEP46 first.

**A GPU fault ended the session** (§8): CUDA context creation now fails process-wide. One cell of the control
arm is missing because of it. Everything pre-registered was collected first.

---

## 0. The verdict in one table

| item | answer | where |
|---|---|---|
| A1 attribution | **NEITHER pre-registered cause dominates.** Of the retrained student's 9 / 17 / 15 false claims at K3 / K6 / K10, ROUTE explains 2 / 3 / 2 and HEAD 2 / 2 / 2; 7 / 12 / 13 are neither. The error is LATERAL: across-ray 11.3–11.6 mm median against along-ray 1.5–3.3 mm, across-dominant on 76–87 % | §1 |
| why | the 2 px HEAD bar is RANGE-BLIND. False claims sit at 0.81–0.93 m where one pixel is 9.4–10.9 mm, so a 1.3 px keypoint error already exceeds the 10 mm bar. Median keypoint error expressed in mm on false claims is 10.7–13.4 mm — the whole error | §1.2 |
| A2 mask-aware reduction | works, and is not enough. Precision 0.9646→**0.9685**, 0.9209→**0.9349**, 0.9026→**0.9091** (bar 0.98); pilot CLEAR p95 **5.83 mm unchanged** (bar 5.6). Recall bit-identical everywhere; keypoint and `c_hat` bit-identical by construction (asserted) | §1.3 |
| A verdict | **STOP.** ROUTE does not dominate and precision stays < 0.98. The named next step (a second confidence output trained on route correctness) is yours to call — and §1.2 says it should be trained on *keypoint* correctness at range, not route correctness | §1.4 |
| B3 J6 mechanism | **BOTH, and separably.** The optical +Z is invariant under J6 to **0.00000°**; J6 rolls the image 1:1 and swings the optical origin on an **83.75 mm** circle, **100 % lateral** to the viewing axis. Held by LEARNING, not by mechanism: plain `NormalisedJointPositionActionCfg`, no clip (the j5 clip is on `right_joint5`), reset −0.342, and v5-S uses 0.124 rad of the URDF's 4.19 | §2 |
| B4 kinematics | **locking J6 costs nothing.** share CLEAR 0.605 free vs 0.628 locked; unclipped-at-CLEAR 0.964 vs 0.961; 200/200 configs have a CLEAR viewpoint either way; j1–j5 distance to the nearest CLEAR viewpoint 0.359 free vs 0.363 locked at matched candidate density | §3 |
| B5 sweep, range | **PASSES everywhere in the pinned box**: drift p90 2.9–4.8 % free, 1.2–2.9 % locked, against a 5 % bar and STEP46's 6.6–8.8 %. The closed-loop range term is the fix | §4 |
| B5 sweep, tight | **FAILS everywhere** (bar 0.85), including at A = 0. Cause identified: v5-S's REALISED envelope is a 3-DoF sliver (j2 1.2 mrad, j4 38 mrad wide). The same controller in the full 0.9 command envelope reaches **0.929–0.960** at A = 0 and drives theta to 0.1° | §4 |
| B5 J6 free vs locked | **J6 MATTERS, dynamically**: in the pinned box, tight 0.75 free vs 0.39 locked at A = 0, and CLEAR-within-one-revolution is non-overlappingly higher for free at A = 0.10 / 0.20 / 0.30. J6 is the only joint with travel left in that box | §4.2 |
| B5 recovery vs STEP46 | **FAILS the bar.** Best pinned-box recovery 0.419–0.512 (free, A = 0.30) against STEP46's 0.476–0.609. The full-envelope arm reaches 0.558–0.609 | §4.3 |
| B6 hand-off | **FAILS in both.** J6 free: the null-space return converges on **2.3–3.9 %** of envs in 120 steps, v5-S gets the arm back 21.6–24.6° off, and 29.7–40.6 % of envs are tight within 30 steps (bar 0.95). J6 locked: hand-back at 11.5–14.0°, 86.7–93.8 % tight within 30 steps | §5 |
| cross-check (a) | PASS. FK 3.9e−16; Jv and Jw vs central difference 1.9e−10 / 2.9e−10 on 200 states, bar 1e−6 | §6 |
| cross-check (b) | radial share of the primitive's own displacement 0.12–0.18 after 100 steps (STEP46: 0.27), still 0.29–0.48 in the first steps. Bar 0.01 not met; the closed loop CORRECTS range rather than preventing radial motion | §6 |
| cross-check (d) | not defined in the task text; read as (d1) box containment and (d2) range constraint. **(d1) holds on 5 of 6 joints** (< 0.03 rad); j4 is outside its 38 mrad box on 41–49 % of samples by 0.16–0.24 rad median. **(d2) holds** — §4's drift column | §6 |
| wall-clock | 3 h 30 min, 74 Isaac rollouts | §7 |

---

## 1. A — where the false claims come from

`scripts/vision/ap0c_route_attribution.py` (new). Inference only, existing checkpoints, existing STEP45
renders, no training, no threshold moved. 8.1 s for both checkpoints x five sets.

**Definitions, the task's.** A claim is FALSE when `c_hat >= 0.90` and the 3-D error exceeds 10 mm.
ROUTE = the 1 px depth disk the D1a reduction reads AT THE PREDICTED KEYPOINT returns a surface nearer than
the target's own near surface by more than 20 mm (`z_used < pc_z (1 - R/|pc|) - 0.020`); `z_used` is
recomputed with the same `p4_smoke_p2.core_percentile_t` the head runs, at the head's own (u, v), so it is
the number the route used. HEAD = the predicted keypoint is more than 2 px from `uv_star`.

### 1.1 The split (retrained seed 20260901, the STEP46 val-selected checkpoint)

| set | false claims | ROUTE only | HEAD only | BOTH | NEITHER | along-ray med mm | across-ray med mm | across-dominant | kp px p90 | kp error in mm | median range m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 3 | 1 | 0 | 0 | 2 | 3.30 | 9.88 | 0.67 | 1.73 | 10.66 | 0.79 |
| K3 | 9 | 1 | 1 | 0 | 7 | 1.59 | 11.64 | 0.78 | 2.20 | 13.40 | 0.93 |
| K6 | 17 | 3 | 2 | 0 | 12 | 3.33 | 11.54 | 0.76 | 1.95 | 12.40 | 0.81 |
| K10 | 15 | 1 | 1 | 0 | 13 | 1.54 | 11.31 | 0.87 | 1.76 | 12.65 | 0.82 |
| pilot test < 1 m | 3 | 2 | 0 | 0 | 1 | **95.58** | 7.30 | 0.33 | 1.53 | 9.07 | 0.74 |

The FROZEN student, for comparison: K3 5 false claims (1 ROUTE, 0 HEAD, 4 neither), K6 3 (1, 0, 2), K10 0,
sphere 0, pilot 1 (0, 0, 1). Same shape, fewer of them, because the frozen student withholds instead.

The CLEAR tail (`err > 5 mm`, the population behind the pilot's p95) is even more one-sided: **across-ray
dominant on 100 % of frames** on every set for the retrained student, across 6.1–7.3 mm against along-ray
0.8–1.3 mm, n = 26 / 46 / 44 / 40 / 16 (sphere / K3 / K6 / K10 / pilot).

### 1.2 The bar the task set is range-blind, and that is the finding

The 3-D error decomposes exactly into a component ALONG the true ray, which only the depth route can
produce, and one ACROSS it, which only the keypoint can produce. One pixel of keypoint error is `z/fx`
metres of lateral error: at fx = 85.5066 and the 0.81–0.93 m where the false claims actually live, that is
**9.4–10.9 mm per pixel**. So a keypoint 1.3 px off — comfortably inside the 2 px HEAD bar — already spends
the entire 10 mm error budget. Expressed in millimetres the median keypoint error on false claims is
10.7–13.4 mm, i.e. the whole error. The "NEITHER" column is not a third mechanism; it is HEAD, measured with
a bar that does not scale with range.

The two ROUTE cases on the pilot are real and different in kind: their median along-ray error is 95.6 mm, an
order of magnitude outside anything the keypoint can cause. Those are the frames a leaf or a link put inside
the disk, and they are exactly the frames the mask removes.

### 1.3 The mask-aware reduction (D1d candidate)

One thing changes, at inference only: the `valid` mask handed to the reduction becomes
`valid AND detect_red_blob(rgb, depth).mask`, so the 1 px disk is intersected with the detected target's own
pixels. An empty intersection fires the head's EXISTING `ok = False` fallback (`z = z_learned`) unchanged.
`u`, `v` and `c_hat` are asserted bit-identical between the two routes — the mask cannot move the keypoint or
the confidence, only the range.

| checkpoint | set | precision | → masked | recall | → masked | CLEAR p95 mm | → masked | false claims |
|---|---|---|---|---|---|---|---|---|
| frozen | K3 | 0.9770 | 0.9770 | 0.8826 | 0.8826 | 9.19 | 9.19 | 5 → 5 |
| frozen | K6 | 0.9750 | 0.9750 | 0.5860 | 0.5860 | 12.93 | 12.93 | 3 → 3 |
| frozen | K10 | 1.0000 | 1.0000 | 0.2761 | 0.2761 | 16.99 | **16.06** | 0 → 0 |
| frozen | pilot | 0.9960 | 0.9960 | 0.9844 | 0.9844 | 2.93 | 2.93 | 1 → 1 |
| retrained | sphere | 0.9843 | 0.9843 | 0.9892 | 0.9892 | 6.82 | 6.82 | 3 → 3 |
| retrained | K3 | 0.9646 | **0.9685** | 0.9957 | 0.9957 | 8.67 | 8.67 | 9 → 8 |
| retrained | K6 | 0.9209 | **0.9349** | 0.9516 | 0.9516 | 9.70 | 9.70 | 17 → 14 |
| retrained | K10 | 0.9026 | **0.9091** | 0.9030 | 0.9030 | 10.57 | 10.57 | 15 → 14 |
| retrained | pilot | 0.9886 | **0.9962** | 0.9922 | 0.9922 | 5.83 | 5.83 | 3 → 1 |

It never hurts: recall is identical in all ten cells and precision is equal or better in all ten. It fixes
what it is aimed at — the two pilot ROUTE claims, precision 0.9886 → 0.9962 — and it cannot touch a lateral
error, which is 76–87 % of the false claims and 100 % of the CLEAR tail.

### 1.4 Verdict — STOP

Pre-registered: "if ROUTE dominates, precision >= 0.98 at every K and the pilot p95 under 5.6 mm; if HEAD
dominates or precision stays < 0.98: report and STOP". ROUTE does not dominate, precision stays at
0.9091–0.9685, and the pilot p95 is 5.83 mm. **STOP.** Nothing was tuned, the mask-aware route is NOT
adopted, and the retrained checkpoint remains a candidate.

One correction to the plan that follows from §1.2: the named fix, "a second confidence output trained on
route correctness", would not catch these. The failing frames have a correct route and a keypoint that is
1–2 px off at 0.9 m. What a `claim_hat` has to be trained on is the *10 mm correctness of the whole
estimate*, which is dominated by keypoint precision at range — i.e. it must see range, or the same 1.5 px
will be safe at 0.3 m and fatal at 0.9 m.

---

## 2. B3 — where v5-S's J6 is held, and what J6 does

**Where it is held.** Not by the action term: v5-S's left arm uses a plain
`NormalisedJointPositionActionCfg` (`dual_piper_v5s_env_cfg.py`), and `J5ClippedNormalisedJointPositionAction`
clips `right_joint5`, the reacher's — `dual_piper_j5_clipped_action.py:88`. Not by a limit: the URDF gives
`left_joint6` ±2.0944 rad. It is held by the RESET and by LEARNING: `v5s_regime.py:46`
`HOME_POSE_K1 = (-1.4639, 0.2013, -0.2473, -1.202, -0.7802, -0.342)`, and over three A = 0 rollouts
(3 seeds × 128 envs × 960 post-settle steps) the measured j6 stays in **[−0.351, −0.042]**, median −0.19,
per-episode range 0.124–0.128 rad, with the policy's own action on j6 at rms 0.10 and never at the |a| = 1
wall. **v5-S exercises 3 % of J6's travel.**

**What J6 does.** `URDF_OPTICAL_OFFSET_POS = (-0.08374, 0.001113, 0.035)`,
`URDF_OPTICAL_OFFSET_QUAT = (0.92388, 0.0, 0.0, -0.382683)` (`dual_piper_vision_env_cfg.py:153-154`) — a pure
−45° rotation about link6's z plus a translation; `left_joint6` axis is `[0, 0, 1]` in its own frame. So the
optical +Z and link6's z are the same axis, and rotating J6 CANNOT tilt the view. Measured on the FK chain:

| ΔJ6 | viewing-axis tilt | roll about the viewing axis | optical origin moves | of which lateral |
|---|---|---|---|---|
| +0.20 rad (11.5°) | **0.00000°** | +11.459° | 16.72 mm | 16.72 mm (100 %) |
| +0.50 rad (28.6°) | **0.00000°** | +28.648° | 41.44 mm | 41.44 mm (100 %) |
| +1.00 rad (57.3°) | **0.00000°** | +57.296° | 80.30 mm | 80.30 mm (100 %) |

Lever arm |t_xy| = **83.75 mm**. J6 is a pure image roll plus a pure tangential translation of the camera —
which is exactly the motion AP-1's primitive is trying to buy, at zero cost in pointing direction. What it
cannot do is re-aim, which is why §3 finds it worthless kinematically.

---

## 3. B4 — the kinematic table, locked vs free (pure geometry, 6 s)

`scripts/vision/ap1_j6_kinematics.py` (new), on STEP45's `viewpoints.npz`: 200 K = 6 configurations ×
~19,760 in-frustum viewpoints each, every one carrying its 6-D joint vector and its regime under the label's
own rule. Nothing re-rendered. J6 LOCKED = the viewpoints whose j6 lies in the band v5-S occupies
(|j6 + 0.19| ≤ 0.064) — **3.24 %** of them, 648 per configuration.

| quantity (median over 200 configs) | J6 FREE | J6 LOCKED | FREE, density-matched |
|---|---|---|---|
| share CLEAR | 0.6047 | **0.6284** | — |
| share PARTIAL | 0.3284 | 0.3173 | — |
| share HIDDEN | 0.0134 | 0.0121 | — |
| unclipped silhouette at CLEAR viewpoints | 0.9635 | 0.9611 | — |
| configs with a CLEAR viewpoint | 200 / 200 | 200 / 200 | — |
| 6-D nearest-CLEAR distance, med (rad) | 0.3130 | 0.3647 | 0.5605 |
| **j1–j5 nearest-CLEAR distance, med (rad)** | 0.1758 | **0.3625** | **0.3589** |
| j1–j5 nearest-CLEAR distance, p90 (rad) | 0.2493 | 0.5256 | 0.5034 |

**The density trap, handled.** Locking j6 keeps 3 % of the samples, so a raw nearest-neighbour distance
measures the sampling. The comparable number is the last column: the same PARTIAL sources, the same
candidate count, distances measured in the joints that must actually move. **0.3625 locked versus 0.3589
free — a 1 % difference.** Unlocking J6 adds no reach to a CLEAR viewpoint. It cannot: it does not move the
viewing direction, and occlusion by a leaf is a property of the camera–target line, which an 84 mm lateral
translation barely changes at a 0.32 m median range.

---

## 4. B5 — the A sweep, both J6 configurations, both limit boxes

`scripts/rsl_rl/ap1_osc.py` and `ap1_common.py` (new). Task-space OSC replacing v5-S: analytic roll-free
pointing + tangential v_tan + closed-loop range hold + an active-set CBF, on all six joints. Gains
kp 1.0 /s, wmax 0.12 rad/s, kr 2.0 /s, rho 0.30 m, lam 0.02, klim 4.0 /s; V_MAX 0.04663 m/s pinned exactly
as STEP46. 128 envs, static right arm, K = 6 leaves placed, 3 seeds per cell, 1050 steps.

**Two controller defects were found and fixed before the sweep, both from the plant and not from a metric.**
(i) kp 3.0 with wmax 1.5 demanded 1.2 rad/s of camera rotation from a 0.15 rad/s plant, so every joint sat on
its rate bound (tight 0.134); the gain is now set from the rate limit. (ii) The controller ran its model on
`q_cmd` and integrated `q_cmd` from itself — an open loop around the bridge — so the lag wound the command
into the box corners (theta 4.1° at step 190 → 12.1° at 990, j1/j2/j4 pinned 72/94/66 % of steps). It now
evaluates the task at `q_meas` every step and commands `q_des = q_meas + qdot/k_bridge`, the D2 bridge's own
inverse (k_bridge = 5.0, read from the term). Both diagnostic runs are on disk under `p3_results/ap1_osc/diag_*`.

### 4.1 The table

Comparator D1r2n128 static: in_view (1.000, 1.000), tight<15 (0.892, 0.909). Spans are min–max over 3 seeds.

| box | J6 | A | \|v_tan\| cmd | in_view | tight<15 | vs cmp | **range drift p90** | v_tan real/cmd | radial share | CBF active | inter-arm min | J6 range/env | J6 at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| realised | free | 0 | 0 | 1.0000 | 0.751–0.774 | DEGRADED | 0.033–0.045 | — | 0.214–0.224 | 0.680–0.712 | 0.435–0.439 | 1.118–2.199 | 0.153–0.197 |
| realised | free | 0.10 | 0.00466 | 1.0000 | 0.660–0.705 | DEGRADED | 0.041–0.048 | 1.088–1.282 | 0.197–0.207 | 0.734–0.740 | 0.435–0.444 | 2.092–2.317 | 0.135–0.176 |
| realised | free | 0.20 | 0.00933 | 1.0000 | 0.578–0.665 | DEGRADED | 0.030–0.048 | 0.720–0.814 | 0.202–0.249 | 0.757–0.778 | 0.435–0.442 | 2.192–2.413 | 0.181–0.217 |
| realised | free | 0.30 | 0.01399 | 1.0000 | 0.530–0.544 | DEGRADED | 0.029–0.030 | 0.566–0.586 | 0.245–0.249 | 0.776–0.782 | 0.435–0.439 | 2.182–2.190 | 0.162–0.177 |
| realised | free | 0.45 | 0.02098 | 1.0000 | 0.472–0.504 | DEGRADED | 0.033–0.034 | 0.504–0.539 | 0.230–0.240 | 0.798–0.799 | 0.435–0.438 | 2.103–2.189 | 0.093–0.119 |
| realised | locked | 0 | 0 | 1.0000 | 0.389–0.418 | DEGRADED | 0.012–0.015 | — | 0.270–0.290 | 0.766–0.771 | 0.443–0.449 | 0.071–0.082 | 0.000 |
| realised | locked | 0.10 | 0.00466 | 1.0000 | 0.362–0.376 | DEGRADED | 0.015–0.017 | 0.700–0.851 | 0.301–0.330 | 0.779–0.783 | 0.439–0.450 | 0.071–0.082 | 0.000 |
| realised | locked | 0.20 | 0.00933 | 1.0000 | 0.313–0.345 | DEGRADED | 0.020–0.022 | 0.504–0.584 | 0.306–0.314 | 0.817–0.825 | 0.437–0.450 | 0.071–0.082 | 0.000 |
| realised | locked | 0.30 | 0.01399 | 1.0000 | 0.345–0.393 | DEGRADED | 0.025 | 0.465–0.507 | 0.339–0.342 | 0.833–0.836 | 0.436–0.446 | 0.071–0.082 | 0.000 |
| realised | locked | 0.45 | 0.02098 | 1.0000 | 0.363–0.418 | DEGRADED | 0.028–0.029 | 0.424–0.453 | 0.334–0.350 | 0.854–0.858 | 0.436–0.441 | 0.071–0.082 | 0.000 |
| full 0.9 | free | 0 | 0 | 0.999–1.000 | **0.929–0.960** | DEGRADED | 0.020–0.024 | — | 0.246–0.257 | 0.416–0.430 | 0.408–0.417 | 1.008–1.055 | 0.026–0.032 |
| full 0.9 | free | 0.20 | 0.00933 | 0.974–0.989 | 0.778–0.796 | DEGRADED | 0.024–0.025 | 1.095–1.202 | 0.128–0.134 | 0.478–0.508 | 0.198–0.242 | 1.244–1.653 | 0.040–0.058 |
| full 0.9 | free | 0.45 | 0.02098 | 0.998–0.999 | 0.565–0.578 | DEGRADED | 0.035–0.037 | 0.817–0.828 | 0.166–0.169 | 0.627–0.629 | 0.303–0.377 | 1.630–1.636 | 0.037–0.041 |
| full 0.9 | locked | 0 | 0 | 0.879–0.924 | 0.582–0.673 | DEGRADED | 0.036–0.039 | — | 0.116–0.123 | 0.543–0.563 | 0.086–0.089 | 0.071–0.082 | 0.000 |
| full 0.9 | locked | 0.20 | 0.00933 | 0.830–0.881 | 0.470–0.544 | DEGRADED | 0.043–0.044 | 1.557–1.673 | 0.142–0.153 | 0.485–0.524 | 0.159–0.179 | 0.071–0.082 | 0.000 |
| full 0.9 | locked | 0.45 | 0.02098 | 0.913–0.926 | 0.328–0.333 | DEGRADED | 0.071–0.072 | 0.903–0.921 | 0.236–0.237 | 0.666–0.668 | 0.093–0.146 | 0.071–0.079 | 0.000 |

**Range: the pre-registered bar is met in the pinned box at every A in both configurations** (2.9–4.8 % free,
1.2–2.9 % locked, bar 5 %) — against 6.6–8.8 % for STEP46's joint-space residual at the same amplitudes.
Making the range a feedback term rather than a construction is what bought that, and it is the one clear win.
In the full box the constraint is weaker (3.6–7.2 % locked) because the arm can actually translate: some envs
fly the camera to **8.1 cm** from a 25 mm target, which is what broke the raster (§8).

**Tight: the bar is missed everywhere, INCLUDING at A = 0**, so within the pinned box the sweep cannot
measure the primitive at all. The full-envelope control settles it: the same controller, same gains, same
seeds, tight **0.929–0.960 at A = 0** and theta driven to 0.1°. The binding constraint is the limit box the
task pinned: intersecting v5-S's realised joint range with the 0.9 command envelope leaves **j2 1.2 mrad and
j4 38 mrad wide**, i.e. a 3-DoF arm (j1, j3, j5, and j6 when free). v5-S itself points well there only
because it does nothing else; add a tangential velocity and a range constraint and there is no room left.

### 4.2 J6 free vs locked — J6 matters, but not for the reason §3 tested

| box, A | free | locked | verdict |
|---|---|---|---|
| realised A = 0 | 0.233–0.372 | 0.256–0.302 | overlaps |
| realised A = 0.10 | 0.372–0.395 | 0.233–0.302 | **J6 MATTERS** |
| realised A = 0.20 | 0.419–0.478 | 0.279–0.372 | **J6 MATTERS** |
| realised A = 0.30 | 0.419–0.512 | 0.279–0.372 | **J6 MATTERS** |
| realised A = 0.45 | 0.395–0.478 | 0.326–0.395 | overlaps |

(CLEAR-within-one-revolution, non-overlap rule. The full-box rows of this comparison are NOT valid: its free
cells were rastered at ×4 and its locked cells at ×1 after the memory fix, §8. The pinned box is uniformly
×4.)

And on pointing the gap is much larger: tight 0.751–0.774 free versus 0.389–0.418 locked at A = 0. The
kinematic study said J6 adds no reach, and it does not — but inside v5-S's realised box **J6 is the only
joint with travel left** (3.77 rad against j2's 0.0012 and j4's 0.0385), so locking it removes a third of the
usable freedom. J6's value here is redundancy, not viewpoint: the answer differs by box, and both halves are
in the record.

### 4.3 Recovery by pure motion, against STEP46

Best pinned-box figure is 0.419–0.512 (free, A = 0.30) against STEP46's joint-space 0.476–0.609 at the same
amplitude — **the pre-registered "higher than STEP46" FAILS**. The full-envelope arm reaches 0.558–0.609 at
A = 0.45. d(vf)/dt on PARTIAL rises monotonically with A in every configuration (0.017→0.051 free,
0.025→0.044 locked, pinned box), so the primitive does move visibility; it simply cannot outrun a controller
that is spending its freedom on pointing.

---

## 5. B6 — the hand-off, both configurations

Three phases: v5-S settles, the OSC takes over at a RANDOM step (200–257, drawn per seed) and runs A = 0.30
for 200 steps, then J6 is returned to v5-S's value through the null-space projector of the pointing task for
120 steps, then v5-S is handed the arm back for 150 steps.

| J6 | RECOVER tight<15 | RECOVER drift p90 | J6 return steps med / p90 | fraction converged | pointing during return med / p95 | pointing at hand-back |
|---|---|---|---|---|---|---|
| free | **0.955–0.972** | 0.016–0.017 | 0.0–98.0 / 70.2–101.2 | **0.023–0.039** | 16.9–17.9° / 31.1–38.9° | 21.6–24.6° |
| locked | 0.778–0.926 | 0.020–0.021 | 0.0 / 0.0 | 1.000 | 8.5–13.5° / 22.8–26.1° | 11.5–14.0° |

| J6 | v5-S tight, next 30 | next 100 | steady-state reference | envs tight within 30 steps | envs tight AT step 30 | bar |
|---|---|---|---|---|---|---|
| free | 0.175–0.266 | 0.314–0.475 | 0.903–0.928 | **0.297–0.406** | 0.250–0.406 | ≥ 0.95 |
| locked | 0.701–0.781 | 0.835–0.885 | 0.903–0.928 | **0.867–0.938** | 0.867–0.938 | ≥ 0.95 |

Three things worth keeping:

- **The OSC HOLDS tightness far better than it ACQUIRES it.** Handed an already-converged state it keeps
  tight at 0.955–0.972 with 1.6 % range drift for 200 steps in the same box where the sweep reads 0.53.
  §4's tight column is dominated by convergence from 14° inside a 3-DoF box; that is a fair reading of the
  sweep's design, and this row is the fair reading of the primitive.
- **The J6 return does not work.** With a 5-row task and 6 columns the null space is one-dimensional and
  barely contains j6, so the projected return moves it a little and the CBF clips the rest: 2.3–3.9 % of envs
  reach |Δj6| < 0.01 rad in 120 steps, and the median converged step is 0 for the envs that started there.
  **The cost of J6 freedom is a return that does not complete**, and it is the number the task asked for.
- **Both configurations FAIL the 95 % bar**, but the control shows the cost cleanly: locked hands back at
  11.5–14.0° and recovers 87–94 % of envs within 30 steps; free hands back at 21.6–24.6° and recovers
  30–41 %. The difference — roughly 50 points of recovery — is what a policy's reward would have to price if
  it is allowed to use J6.

---

## 6. Cross-checks

**(a) Jacobian — PASS.** 200 random states in the URDF limits, central difference h = 1e−6: max |dJv|
1.876e−10, max |dJw| 2.869e−10, bar 1e−6; the chain reproduces `perception.fk.left_base_to_link6` to
3.886e−16. Run at start-up in every process and it aborts on failure.

**(b) Orthogonality, paired — the bar is not met, the number improves.** The A = 0 run of the same seed and
configuration is the control: no pixel feeds back into this loop, so the two runs share the last pre-control
state bit-exactly (asserted), and `op(A) − op(0)` is the primitive's own displacement.

| config | 1 step | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| realised free A = 0.30 | 0.469 | 0.447 | 0.404 | 0.341 | **0.142** |
| realised free A = 0.45 | 0.476 | 0.454 | 0.416 | 0.368 | **0.118** |
| realised locked A = 0.30 | 0.372 | 0.324 | 0.276 | 0.234 | **0.140** |
| realised locked A = 0.45 | 0.349 | 0.327 | 0.366 | 0.218 | **0.074** |

STEP46's joint-space residual sat at 0.234–0.341 after 30 steps and did not fall. Here the share DECAYS with
time, which is the closed-loop range term doing its job: it does not prevent radial motion, it corrects it.
The instantaneous bar of 0.01 is still missed by an order of magnitude, and calling range "held by
construction" remains wrong.

**(c)** inherited from STEP46, not re-run: A = 0 there reproduced D1r2n128 seed 12345 bit-identically on
`theta_deg` and `q_left` for all three seeds. The OSC replaces the policy, so it has no A = 0 identity to
reproduce; its A = 0 rows are the internal control instead.

**(d) — NOT DEFINED IN THE TASK TEXT.** Read here as the two properties an OSC with a CBF must have.
**(d1) box containment**: the command is inside the box by construction (the active set can only shrink
|qdot|, and `q_cmd` is clamped). On the realised joint state, five of six joints stay within 0.03 rad of the
box; **j4 is outside on 41–49 % of samples, median 0.16–0.24 rad, max 1.35 rad**, because its box is 38 mrad
wide and v5-S's own plant sits 0.29 rad below the commandable floor. That is the box, not the controller.
**(d2) range constraint**: §4's drift column — met at every A in the pinned box.

---

## 7. Wall-clock

| stage | time |
|---|---|
| A: attribution + mask-aware, two checkpoints × five sets | 8 s |
| B3: J6 geometry and usage, from the URDF and the STEP46 dumps | < 1 min |
| B4: kinematic study, 200 configs × 3.95 M viewpoints | 6 s |
| B5: OSC build + 8 diagnostic rollouts (two controller defects) | ~35 min |
| B5: sweep, 30 pinned + 17 control rollouts | ~70 min |
| B6: 6 hand-off rollouts | ~9 min |
| session end to end | **~3 h 30 min**, 74 Isaac rollouts |

## 8. What broke, and what is missing

- **`fullbox_j6locked_A0.45_seed12347` is missing.** It hung for 48 min (the known VRAM stall), was killed,
  and the retry died with `CUDA error 999` / "No device could be created". The card is now wedged
  process-wide: `torch.cuda.is_available()` returns False while `nvidia-smi` still reports the GPU at 1119
  MiB and 14 % with no compute apps. **Recovery needs your hand** — clear any stale process holding the
  device, then `sudo nvidia-smi --gpu-reset`, or reload the nvidia modules, or reboot. I did not attempt any
  of those: they are system-level, and `DISPLAY=:0` is in use by the demo path.
- **The full-box arm's vf columns are not comparable between free and locked.** In that box the OSC brings
  the camera to 8.1 cm from the target, where the ×4 raster window exceeds 770 px. My own tripwire aborted 12
  runs on that; I replaced the assert with a recorded maximum and lowered the raster's element budget to fit
  the ~700 MB of VRAM Isaac leaves free, and re-ran the survivors at ×1. All `fullbox_j6free_*` cells are ×4,
  all `fullbox_j6locked_*` are ×1. tight, range drift, CBF and in_view are raster-independent and comparable;
  vf, d(vf)/dt and the recovery column are not. **The pinned box is uniformly ×4 and its J6 comparison
  stands.**
- The camera reaching 8 cm is itself a result: in the full envelope the range term holds the median but not
  the tail.

## 9. Files

New: `scripts/vision/ap0c_route_attribution.py`, `scripts/vision/ap1_j6_kinematics.py`,
`scripts/rsl_rl/ap1_osc.py`, `scripts/rsl_rl/ap1_common.py`, `scripts/rsl_rl/aggregate_ap1_osc.py`,
`scripts/rsl_rl/aggregate_ap1_handoff.py`, this file.
Results: `p3_results/ap0/route_attribution/`, `p3_results/ap1/j6_kinematics/`, `p3_results/ap1_osc/`
(30 pinned + 17 control + 6 hand-off + 8 diagnostic runs, `aggregate.md`, `handoff.md`).
Untouched: v5-S, v5-R, the sim-v1 student, the STEP46 candidate checkpoint, `freeze/sim-v1`.

## 10. What I would put to you next

1. **AP-0c is closed by the STOP rule.** If you want the claim gate fixed, the target is a `claim_hat`
   trained on 10 mm correctness WITH range as an input, not on route correctness — §1.2. That is a retrain
   and it is your call.
2. **AP-1's pinned limit box is the wrong box, and that is now measured, not argued.** The same controller
   scores 0.93 on tight in the full 0.9 command envelope and 0.75 in v5-S's realised one. Either the
   primitive gets the command envelope and the realised envelope becomes a soft cost, or AP-2 inherits a
   3-DoF arm.
3. **J6's value is redundancy, not viewpoint** (§3 vs §4.2), and its price is a hand-off that does not
   complete (§5). If a policy is allowed to move J6, the return has to be part of the action space or part
   of the reward — not a null-space afterthought.
4. Nothing here is committed. Fifteen files are new or modified across STEP46 and STEP47.
