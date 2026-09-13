# STEP 46 — AP-0b and AP-1. The render env with `occluder=None` IS bit-identical to the frozen path (and the student-in-the-loop path is not reproducible at all, for a reason). Retraining on leaves FIXES the calibration gap and FAILS precision — STOP. The joint-space tangential primitive degrades `tight<15` at A = 0.10 and is 27 % radial in the plant — STOP, AP-2 waits.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student
`phaseC_seed20260902_selected.pt`, everything on `freeze/sim-v1`. Nothing committed. Read STEP45 first.

---

## 0. The verdict in one table

| item | answer | where |
|---|---|---|
| STEP 0 bit-identity | **PASS in the only form that is answerable.** `RenderEnv(occluder=None)`, render on, pixels UNFED: **29/29 arrays bit-identical in BOTH conditions**, and equal to the no-render comparator `D1r2n128_seed12345` on 28/28 shared arrays. With the STUDENT in the loop nothing is reproducible: the SAME code run twice diverges from step 0 | §1 |
| AP-0b.1 generation | 5,100 frames, 510 episodes, 297 s; realised episode mix leaf 0.5020 / sphere 0.3020 / none 0.1961; **gates on the sphere portion 6/7 PASS, `G5_mean_dv_px` INVESTIGATE** (−0.0111 px, band [−0.0080, +0.0273], hard bar 0.15); census `frac_finite_depth` is **0.355× the pilot's** | §2 |
| AP-0b.2 retrain | 3 seeds, protocol unchanged; val-selected **seed 20260901** (val CLEAR med 2.213 mm, step 4750) | §3 |
| AP-0b.3 acceptance | **FAILS.** Calibration is FIXED (top-bin gap −0.209 → −0.021 at K10) and precision is BROKEN (0.9646 / 0.9209 / 0.9026 at K3/K6/K10, bar 0.98); recall fails at K10 (0.903, bar 0.95); pilot Gc1 0.9886 PASSES but **Gc2 p95 regresses non-overlappingly** (5.83–6.74 vs STEP32's 2.93–5.56) | §3 |
| shortcut hypothesis | **NOT supported.** CLEAR 3-D error under leaves 2.87/3.84/4.69 → 2.37/2.97/3.17 mm, but the sphere/pilot reference moved WITH it (1.49 → 2.06, 1.21 → 1.74). The leaf-vs-trained ratio stays 1.2–1.5× | §3.3 |
| AP-1 xcheck (a) Jacobian | **PASS**, max \|dJ\| 1.876e−10 on 200 states at h = 1e−6 (bar 1e−6); FK vs `perception.fk` 3.9e−16 | §4.1 |
| AP-1 xcheck (b) orthogonality | **FAIL**, both forms. Commanded: radial share 0.003 med (0 undamped). Realised, plant drift differenced out: **0.23–0.33 med, 0.37–0.51 p90** — the bar was 0.01 | §4.2 |
| AP-1 xcheck (c) A = 0 vs D1r2n128 | **PASS**, `theta_deg` and `q_left` bit-identical on all 3 seeds; the only difference is float32-vs-float64 reduction of the SAME boolean array in the `tight` summary (7th decimal) | §4.3 |
| AP-1 sweep | **A = 0.10 already degrades** `tight<15` (0.634–0.646 vs comparator 0.892–0.909, non-overlapping) and range drift is 6.6–7.0 % (bar 5 %). The pre-registered fallback fires: **task-space composition, AP-2 waits** | §5 |
| vf along the orbit | first measurement: d(vf)/dt on PARTIAL 0.060–0.080 /s; PARTIAL configs reaching CLEAR within one revolution **0.21–0.28 at A = 0 → 0.48–0.61 at A = 0.30** | §6 |
| wall-clock | 1 h 08 min end to end | §7 |

---

## 1. STEP 0 — bit-identity of `RenderEnv(occluder=None)`

Four runs, seed 12345, 128 envs, R-deploy + HOME + the frozen REST anchor, both conditions, every array in
`per_env_{static,moving}.npz` plus the four gate scalars. "frozen" = `git show HEAD:…v5s_student_adapter.py`
(identical to the `sim-v1-phase1b-closed-2026-09-05` tag: the only file that differs between the tag and HEAD
is `v5s_phase1b.py`), swapped in for the run and restored after.

| comparison | static | moving | verdict |
|---|---|---|---|
| **frozen vs AP-0 adapter, render on, pixels UNFED** (`--variant none --render`) | **29/29** arrays bit-identical | **29/29** | **BIT-IDENTICAL** |
| the same unfed render-on run vs `D1r2n128_seed12345` (no render at all) | 28/28 shared arrays | 28/28 | bit-identical (re-confirms STEP38) |
| CONTROL: the SAME (AP-0) code run twice, `--variant student` | 27/54 | 18/54 | **not reproducible** |
| frozen vs AP-0 adapter, `--variant student` | 27/54 | 19/54 | not reproducible, same size as the control |

Divergence in the student runs starts at **step 0** and grows: `max |dq_left|` 3.0e−7 (control) / 6.7e−7 (test)
at step 0, 2.7e−4 / 3.2e−4 at step 100, **0.141 / 0.141 rad at step 1049**; `max |dtheta|` 7.98° / 12.29°
(static). The control and the test are the same size, so the AP-0 edit is invisible inside the noise.

**Why the student path cannot be bit-identical, and why that is not a defect.** STEP32 §2 measured the RTX
renderer's run-to-run noise directly: 3.87 % of RGB pixels differ between two renders of the SAME scene,
0.006 % by more than 8/255, and 0.37 % of finite depth pairs differ. In `--variant student` those pixels go
through the student CNN into the observation and back into the policy, so an LSB of render noise is amplified
by 1,050 steps of closed loop. With `--variant none` the pixels are rendered and never read, which is why that
run is bit-exact. The AP-0 edit is on the SCENE side (`_place_occluders` is called only when
`cfg.ap0_occluder is not None`), and the unfed test is what isolates it.

**What this licenses:** AP numbers produced with the render scene and no student in the loop — every AP-1
number in §4–§6 — are comparable with sim-v1. AP numbers with the student in the loop are not bit-comparable
with anything, ever; they need a 3-seed span, which is what STEP38's protocol already does.

---

## 2. AP-0b task 1 — the 5k mixed-occluder set, and the batched generator's gate run

`/mnt/data/datasets/p4/ap0b_leafmix_5k` (49 MB), seed 20260906, N = 64, `--range-envelope pilot`
`--principal-point nominal` `--settle-steps 240 --settle-tol-mm 0.03`, HOME settle tail **0.01718 mm/step**
(bar 0.03), live K = expected K to 0.00000, worst camera-pose residual 0.890 mm. 5,100 frames in 510
episodes (2 env-episodes sat out), splits train 3560 / val 440 / test 460 / ood 640, **297 s = 58.2 ms/frame**
(settle 48.2, plan 2.2, render+readback 2.0, label 2.5), extrapolating to 2.43 h for 150 k at the 50 W cap.

New in `p3_isaac_batched.py`: `--occluder mix --mix-fracs leaf=0.50,sphere=0.30,none=0.20`. The kind is drawn
per (env, episode) from a **separate** stream `SeedSequence([seed, 7777])` and allocated exactly over all
512 (env, episode) pairs — per-env allocation cannot carry 0.30 with 8 episodes per env, and a separate stream
leaves the per-env posture/target streams untouched, so `--occluder sphere` still draws exactly what it drew
before. A leaf episode draws K uniformly over `LEAF_K_LEVELS`; a sphere episode consumes the pilot's 60/15/25
schedule, allocated exactly over that env's sphere frames.

### 2.1 Realised mix (the label is measured on leaf/none frames, never planned)

| kind | frames | frac | episodes | CLEAR | PARTIAL | HIDDEN | green px % |
|---|---|---|---|---|---|---|---|
| sphere | 1540 | 0.3020 | 154 | 0.6000 | 0.1532 | 0.2468 | 0.86 |
| leaf | 2560 | 0.5020 | 256 | 0.6035 | 0.3109 | 0.0855 | 3.00 |
| — K = 3 | 950 | 0.1863 | 95 | 0.7526 | 0.1926 | 0.0547 | 1.70 |
| — K = 6 | 750 | 0.1471 | 75 | 0.6067 | 0.3000 | 0.0933 | 3.10 |
| — K = 10 | 860 | 0.1686 | 86 | 0.4360 | 0.4512 | 0.1128 | 4.35 |
| none | 1000 | 0.1961 | 100 | 0.9750 | 0.0050 | 0.0200 | 0.00 |

Whole set: CLEAR 0.6753 / PARTIAL 0.2033 / HIDDEN 0.1214 (pilot 0.5954 / 0.1410 / 0.2636). HIDDEN is carried
by the sphere portion exactly as intended (0.2468 of it). Leaf render check (rendered vf vs the analytic
evaluator on the same discs at the render pose): median \|Δ\| 0.0000 at every K, p90 0.033–0.043, **regime
agreement 0.957–0.965**; the disagreements are the robot's own links in the sightline, the LD-1 mechanism.

### 2.2 The 8 gates, sphere portion (n = 924 CLEAR detections), fixed verdict rule

| gate | value | band | hard bar | pilot | verdict |
|---|---|---|---|---|---|
| G1 p95 3-D mm | 2.1836 | [1.9834, 2.5210] | 6.690 | 2.1314 | PASS |
| G2 med 3-D mm | 1.1164 | [0.9542, 1.1428] | 4.739 | 1.0916 | PASS |
| G3 p95 bearing ° | 0.2085 | [0.1820, 0.2124] | 0.3721 | 0.2067 | PASS |
| G4 p95 range mm | 1.6224 | [1.3591, 1.8553] | 6.444 | 1.5966 | PASS |
| G5 mean du px | +0.0039 | [−0.0248, +0.0295] | 0.15 | 0.0092 | PASS |
| G5 mean dv px | **−0.0111** | [−0.0080, +0.0273] | 0.15 | 0.0016 | **INVESTIGATE** (under bar, outside band) |
| G6 pose residual mm | 0.8900 | — | 1.000 | 0.8032 | PASS |

Not tuned, and the n-correction does not rescue it: STEP15's band assumes ~500 episodes; the sphere portion
has 154, so the honest width is 2·√(1 + 50/154) σ_b = 2.302 σ_b, giving [−0.0096, +0.0290] — **−0.0111 is
still outside, by 0.0015 px**. It is 7.4 % of the hard bar. Every other gate passes on both widths.

**A census deviation the gate has no band for, reported because it is large.** On the sphere portion,
`frac_target_px` 0.00223 (pilot 0.00229, ratio 0.974) and `frac_occluder_px` 0.00864 (0.00804, 1.076) match,
but **`frac_finite_depth` is 0.11629 vs the pilot's 0.32794 (ratio 0.355)** and `frac_structure_px` 0.10541 vs
0.31762 (0.332). The target and the occluder are the same size on the sensor as the pilot's; two thirds of the
pilot's non-target depth returns are absent. The batched generator runs at 24 m spacing (no neighbour robot in
frame) and the single-env pilot had none either, so the difference is in what the postures point at, not in
the scene. This does not move any gate and is not a label defect — it is a distribution difference between
the two generators that should be understood before the 150 k main set is committed to.

---

## 3. AP-0b tasks 2 and 3 — retrain and acceptance. **STOP.**

Three seeds, protocol unchanged (6000 steps, LR 3e-4, batch 32, val-selected on VAL CLEAR 3-D median), all
six standing asserts passed. **Two asserts in `p4_phase_c.py` had the LD-1 pilot's counts hard-coded** and
refused any other dataset: `check_nan_tripwire` asserted exactly 98 NaN-uv HIDDEN train rows (the new set has
35) and `_run_training` asserted 3590/440 train/val rows (the new set has 3560/440). Both are now written as
what they were testing — that such a row EXISTS, and that NO frame is dropped from either split — so the
demonstration and D2d's no-drop guarantee survive on any set. That is the only change to the training path.

| seed | selected step | val CLEAR med mm | new-set test Gc1 | new-set test CLEAR med/p95 |
|---|---|---|---|---|
| **20260901 (selected)** | 4750 | **2.2131** | 0.9903 | 2.17 / 6.52 |
| 20260902 | 4750 | 2.3136 | 0.9832 | 2.40 / 6.22 |
| 20260903 | 6000 (binding) | 2.3060 | 0.9801 | 2.20 / 7.11 |

New checkpoint: `p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt`. The
sim-v1 student is untouched.

### 3.1 Acceptance on the UNCHANGED STEP45 renders, selected seed 20260901

| set | n | top-bin n | mean vf | mean c_hat | **gap** | claimed | **precision** | **recall CLEAR** | false-hi HIDDEN | CLEAR err med / p95 mm | PARTIAL bearing med ° |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 300 | 186 | 0.998 | 0.994 | −0.004 | 0.984 | 0.9843 | 0.989 | 0.000 | 2.06 / 6.82 | 0.70 |
| K3 | 300 | 230 | 0.995 | 0.995 | **+0.000** | 0.996 | **0.9646** | 0.996 | 0.000 | 2.37 / 8.67 | 0.92 |
| K6 | 300 | 187 | 0.991 | 0.984 | **−0.007** | 0.952 | **0.9209** | 0.952 | 0.000 | 2.97 / 9.70 | 0.96 |
| K10 | 300 | 135 | 0.983 | 0.962 | **−0.021** | 0.904 | **0.9026** | **0.903** | 0.000 | 3.17 / 10.57 | 0.94 |
| pilot test < 1 m | 403 | 257 | 0.999 | 0.998 | −0.001 | 0.992 | 0.9886 | 0.992 | 0.000 | 1.74 / 5.83 | 0.69 |

The frozen student on the same four sets, for the comparison (STEP45 §3.1): gap −0.004 / −0.032 / −0.102 /
−0.209, recall 0.984 / 0.883 / 0.586 / 0.276, precision 1.000 / 0.977 / 0.975 / 1.000, CLEAR err 1.49 / 2.87 /
3.84 / 4.69 mm, pilot 0.996 / 0.984 / 1.21 mm.

| pre-registered gate | bar | result | verdict |
|---|---|---|---|
| top-bin \|gap\| at every K | < 0.05 | 0.000 / 0.007 / 0.021 | **PASS** (was 0.032 / 0.102 / 0.209) |
| CLEAR claim recall at every K | ≥ 0.95 | 0.996 / 0.952 / **0.903** | **FAIL at K10** |
| HIDDEN false-high | 0.000 | 0.000 / 0.000 / 0.000 | **PASS** |
| precision | ≥ 0.98 | **0.9646 / 0.9209 / 0.9026** (sphere 0.9843) | **FAIL at every K** |
| pilot test Gc1 | ≥ 0.98 | 0.9886 | **PASS** |
| pilot Gc2 vs STEP32, non-overlap | no regression | med [1.74, 2.10] vs [1.21, 1.83] overlaps; **p95 [5.83, 6.74] vs [2.93, 5.56] does NOT** | **FAIL (p95)** |

All three seeds behave the same way (seed 20260903 reaches precision 0.9790 / 0.9319 / 0.8976 and pilot Gc1
0.9961; seed 20260902 0.9835 / 0.9293 / 0.9403). No seed passes precision at K6 or K10.

**STOP applied.** Per the task: report, do not tune. Nothing was re-run, no threshold was moved, the new
checkpoint is not adopted anywhere and the sim-v1 student remains the one every other script loads.

### 3.2 What the retrain actually did

The trade is legible. The confidence head is now calibrated under leaves — it claims 90–100 % of true-CLEAR
leaf frames instead of 27–88 % — and the position head pays for it: false claims at 10 mm go from 5 / 5 / 0
(frozen, K3/K6/K10) to 9 / 17 / 15, and the pilot's CLEAR p95 goes from 2.93 to 5.83 mm. The head is not
withholding on the frames it gets wrong any more, because it was trained to stop withholding. Precision is
now the binding constraint at every K, which it was not before.

### 3.3 The green-shortcut hypothesis — NOT supported

The prediction was that CLEAR 3-D error under leaves (2.87 / 3.84 / 4.69 mm vs 1.49 on the sphere set) would
return to ~1.5 mm once leaf frames were in the training set. It did not:

| set | frozen | retrained (seed 20260901) | ratio to that model's own sphere set |
|---|---|---|---|
| sphere | 1.49 | 2.06 | 1.00 |
| K3 | 2.87 (1.93×) | 2.37 | 1.15× |
| K6 | 3.84 (2.58×) | 2.97 | 1.44× |
| K10 | 4.69 (3.15×) | 3.17 | 1.54× |
| pilot test | 1.21 | 1.74 | — |

The leaf error fell, but the sphere and pilot errors ROSE by about the same amount, so the model did not
recover 1.5 mm under leaves — it moved to a worse operating point everywhere and closed part of the gap from
the wrong side. Green pixels beside the target still cost 1.2–1.5× on the depth route after training on them.

---

## 4. AP-1 — the tangential primitive, pinned, and its three cross-checks

`scripts/rsl_rl/ap1_orbit.py` (new). Composition, per policy step:

    f      = unit ray optical-origin -> TRUE target;  right = normalise(f x z_world),  up = right x f
    v_tan  = A * V_MAX * (cos(w t) right + sin(w t) up)          w = 0.3 rad/s, |v_tan| constant, _|_ f
    q_res += J^T (J J^T + lam^2 I)^-1 v_tan * dt                 lam = 0.02
    a_fed  = a_v5S + q_res / s                                   then the env's own filter stack

The filter stack is the existing one, unchanged: the \|a\| ≤ 1 envelope clip, the j5 clip, and the D2 bridge's
0.15 rad/s rate clamp with anti-windup. v5-S is fed the true bearing and is not touched.

**V_MAX is pinned as a constant, not re-normalised per pose:** the median over 2000 envelope configurations ×
random unit directions of `QDOT_MAX / ‖J⁺v̂‖_∞` = **0.04663 m/s** (the cost is 3.217 rad/s per m/s at the
median, 1.790 at p10, 6.723 at p90). So A = 0.30 commands 0.01399 m/s, a circle of radius v/ω = 47 mm.
Where a pose is worse than the median the filter bites, and that is measured rather than hidden.

### 4.1 Cross-check (a) — the Jacobian: PASS

200 random states in the URDF joint limits, central difference at h = 1e−6: **max \|dJ\| 1.876e−10**, bar
1e−6. The chain itself reproduces `perception.fk.left_base_to_link6` to 3.886e−16.

### 4.2 Cross-check (b) — orthogonality: FAIL, and the cause is the plant

Three measurements, because the first was confounded:

| form | radial share of the displacement | verdict |
|---|---|---|
| COMMANDED, offline (200 configs): `J·(J⁺v)` vs `f` | med 0.0033, p90 0.0146, max 0.156 at λ = 0.02; **0.00000 exactly at λ = 0**; 0.0002 med at λ = 0.005 | the damped inverse costs 0.3 % |
| naive in-sim: one step from the RESET state, policy held | med 0.132, p90 0.262, max 0.385; median displacement 1.487 mm vs 0.466 mm commanded | **uninformative** — 3× the commanded motion, i.e. mostly the unsettled reset transient |
| PAIRED in-sim: settle 90 steps, then two bit-reproducible runs with the residual ON and OFF, differenced | after 1 / 5 / 10 / 30 steps: med **0.293 / 0.334 / 0.236 / 0.273**, p90 0.514 / 0.463 / 0.368 / 0.419 | **FAIL**, bar 0.01 |

In the paired run the plant's own drift under hold is 0.007–0.044 mm over 30 steps, so the difference IS the
primitive. Its magnitude after 30 steps is 10.98 mm against 13.99 mm commanded (79 %, the bridge's lag), and
**27 % of it is along the ray**. The damped inverse accounts for 0.3 of those 27 points; the rest is that the
six joints do not track their commanded increments at the same rate (rate clamp, envelope clip, per-joint PD),
so the realised `J·Δq` is not parallel to `v_tan`. **"Range is held by construction" is true of the command
and false of the executed motion.** λ = 0.005 would remove the damping's 0.3 % and was NOT applied — changing
it after seeing the result would be tuning, and it is not the binding term.

### 4.3 Cross-check (c) — A = 0 vs D1r2n128 seed 12345: PASS

`theta_deg` (1050×128) and `q_left` (1050×128×6) are **bit-identical on all three seeds**, `in_view_frac` is
identical. The one difference is `tight<15`: 0.9011637568 (comparator) vs 0.9011637370 (AP-1). Recomputing
the comparator's own array both ways shows float32 accumulation gives its number exactly and float64 gives
mine exactly — the same boolean array, two reduction dtypes, 7th decimal. The rollout is bit-identical; the
leaves, the wrist camera and the marker are neutral.

---

## 5. AP-1 sweep — A is bounded below 0.10

128 envs, static right arm, 3 seeds (12345/12346/12347) per A, one axis. Comparator D1r2n128 static:
in_view (1.000, 1.000), tight<15 (0.892, 0.909). Non-overlap rule.

| A | \|v_tan\| cmd m/s | in_view | vs cmp | **tight<15** | vs cmp | **range drift p90** | camera speed m/s | v_tan m/s | v_tan/cmd | v_radial m/s | inter-arm min m | rate saturated (worst joint) | v5-S rms a | max \|a_res\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.0000–1.0000 | overlaps | **0.8921–0.9094** | overlaps | **0.0320–0.0330** | 0.0305–0.0309 | 0.0255–0.0258 | — | 0.0146–0.0150 | 0.442 | 0.818–0.829 | 1.043–1.048 | 0 |
| 0.10 | 0.00466 | 1.0000–1.0000 | overlaps | **0.6344–0.6464** | **DEGRADED** | **0.0661–0.0699** | 0.0258–0.0269 | 0.0223–0.0231 | 4.78–4.95 | 0.0108–0.0117 | 0.432 | 0.601–0.626 | 1.074–1.077 | 0.26–0.35 |
| 0.15 | 0.00699 | 1.0000–1.0000 | overlaps | 0.3977–0.4158 | DEGRADED | 0.0784–0.0808 | 0.0219–0.0223 | 0.0192–0.0195 | 2.74–2.79 | 0.0071–0.0077 | 0.431 | 0.593–0.600 | 1.096–1.101 | 0.62–0.65 |
| 0.20 | 0.00933 | 0.9997–1.0000 | overlaps | 0.3754–0.4110 | DEGRADED | 0.0799–0.0817 | 0.0201–0.0203 | 0.0180–0.0182 | 1.93–1.95 | 0.0045–0.0049 | 0.431 | 0.558–0.572 | 1.112–1.117 | 0.54–0.80 |
| 0.30 | 0.01399 | 0.9970–0.9983 | **DEGRADED** | 0.2354–0.2660 | DEGRADED | 0.0848–0.0878 | 0.0208–0.0212 | 0.0194–0.0198 | 1.39–1.41 | 0.0046–0.0047 | 0.431 | 0.450–0.463 | 1.131–1.134 | 0.51–0.68 |

Speeds are decomposed the same way for every row, including A = 0, from the stored trajectory: radial =
\|dR\|/dt, tangential = √(speed² − radial²), post-settle medians.

**Pre-registered reading.** "A ≤ 0.15 keeps tight inside the comparator span with range drift < 5 %;
degradation appears by 0.30. The largest clean A is the policy's bound. If A = 0.10 already degrades, the
primitive has to move to task-space composition and AP-2 waits." **A = 0.10 degrades on both co-primaries**:
`tight<15` falls to 0.634–0.646 against a comparator span of 0.892–0.909 (non-overlapping) and range drift
p90 is 6.6–7.0 % against a 5 % bar. **There is no clean A.** AP-2 waits.

Three things the table says about why:
- **The residual is not the motion.** At A = 0 the camera is already moving at 30.7 mm/s under v5-S alone,
  of which 25.6 mm/s is tangential and 14.8 mm/s is radial — the policy's own pointing motion is 5.5× the
  A = 0.10 command. The realised tangential speed is 4.8× the commanded one at A = 0.10 and falls to 1.4× at
  A = 0.30, i.e. the residual mostly *displaces v5-S's own control* rather than adding to it.
- **v5-S is fighting it, mildly.** Its action RMS rises monotonically 1.045 → 1.134 (it is an absolute
  position action, so > 1 means the clip is active), and rate saturation on the worst joint FALLS 0.82 → 0.45,
  which is the signature of the arm being pushed off the chase it was saturating.
- **Nothing unsafe happens.** Inter-arm minimum is 0.431–0.442 m at every A (bar is contact), in_view stays
  ≥ 0.997, and no new joint-limit behaviour appears: the minimum margin is already **negative at A = 0**
  (−0.27 to −0.29 rad, i.e. the measured joint sits outside the 0.9 command envelope under the PD) and A only
  moves it to −0.33/−0.42. That is a property of the frozen policy, not of the residual, and it is worth its
  own look before any policy is trained on top of this envelope.

---

## 6. vf along the orbit — the first measurement of recovery by pure motion

Analytic ×4-supersampled `visible_fraction` behind the six placed leaves, **every step**, batched on the GPU
and validated at run time against the literal `occluders.leaf_visible_fraction` on 128 live configurations:
**max \|Δvf\| 0.000e+00 and identical pixel counts** (the label's own function, reproduced exactly, not a
second rule). The leaves are placed and read; nothing in the control loop sees them.

| A | vf mean | PARTIAL at the residual start | d(vf)/dt on PARTIAL, med /s | p90 /s | **PARTIAL configs reaching CLEAR within one revolution (628 steps)** |
|---|---|---|---|---|---|
| 0 | 0.742–0.802 | 0.328–0.359 | 0.0765–0.0778 | 0.212–0.244 | **0.209–0.283** |
| 0.10 | 0.745–0.798 | 0.328–0.359 | 0.0662–0.0803 | 0.199–0.251 | 0.279–0.333 |
| 0.15 | 0.748–0.797 | 0.328–0.359 | 0.0603–0.0717 | 0.189–0.240 | 0.302–0.413 |
| 0.20 | 0.738–0.793 | 0.328–0.359 | 0.0576–0.0683 | 0.184–0.228 | 0.381–0.435 |
| 0.30 | 0.734–0.783 | 0.328–0.359 | 0.0624–0.0691 | 0.223–0.247 | **0.476–0.609** |

The PARTIAL-start population is identical across A by construction (the leaves and the reset are the same;
the residual starts after it is measured), so the recovery column is a clean one-axis result: **the tangential
residual roughly doubles the share of PARTIAL configurations that pass through CLEAR within one revolution,
0.21–0.28 → 0.48–0.61.** d(vf)/dt is 0.06–0.08 per second on PARTIAL and does not rise with A — the extra
recovery comes from covering more of the viewing sphere, not from moving through vf faster.

Read against STEP45 §2: the visibility map said a CLEAR viewpoint exists from every PARTIAL configuration
100 % of the time and the nearest one is 0.125 rad away (median). Under the policy, blind motion finds it in
one revolution 21–28 % of the time unaided and 48–61 % with the largest residual. The gap between 100 % and
61 % is what a viewpoint policy would be for; it is also the reason a random walk is not one.

---

## 7. Wall-clock

| stage | time |
|---|---|
| STEP 0: 4 × 128-env rollouts (student control, student test, two unfed render-on) | 14 min |
| 5,100-frame mixed-occluder generation | 297 s |
| Phase C, 3 seeds + 2 reports | 15.5 min |
| AP-1 sweep, 15 runs + the first (b) check | 22.7 min |
| AP-1 paired (b) check, 2 runs | 42 s |
| student acceptance, 3 checkpoints × 5 sets | 18 s |
| **session end to end** (code, runs, this file) | **1 h 08 min** |

## 8. Files

New: `scripts/rsl_rl/ap1_orbit.py`, `scripts/rsl_rl/aggregate_ap1.py`, this file.
Modified: `scripts/vision/p3_isaac_batched.py` (`--occluder mix`, `--mix-fracs`, per-episode kind and K,
realised-mix table, per-K leaf render check, gates and census on the sphere portion when mixed);
`scripts/vision/p4_phase_c.py` (two dataset-pinned asserts rewritten as what they test — 4 lines).
Data: `/mnt/data/datasets/p4/ap0b_leafmix_5k/` (49 MB, not for git).
Results: `p3_results/ap0/bitid/`, `p3_results/ap0/student_retrain/` (3 checkpoints + 3 acceptance reports),
`p3_results/ap1/` (15 sweep runs, `aggregate.md`, `xcheck_b_paired/`).
Untouched: v5-S, v5-R, the sim-v1 student checkpoint, `freeze/sim-v1`.

## 9. What is NOT claimed

- The new student checkpoint is **not** adopted. Every script still loads `phaseC_seed20260902_selected.pt`.
- No AP-3, no AP-2, no policy trained on anything here.
- The vf measurement has **no robot body in it** — it is the leaves' analytic depth only, so self-occlusion
  is not in the recovery numbers (STEP45 §5 carries the same caveat for the instrument).
- The `frac_finite_depth` census gap (§2.2) is reported, not explained.
- A = 0.10 is the smallest amplitude tested; the sweep does not locate the boundary below it, and the
  pre-registered rule says the answer is a different composition, not a smaller number.
