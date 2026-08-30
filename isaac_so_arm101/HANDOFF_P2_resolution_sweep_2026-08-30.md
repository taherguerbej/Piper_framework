# P2 — the resolution sweep, re-run on a fixed harness

Run 2 of P0.5. The blocker fix is applied, all three runs completed (exit 0), and the
run-1 defect is gone by direct measurement. **The pre-registered §6 gate still FLAGS every
cell, so under the project's own rule no headline conclusion is formally licensed** — but
the flag now has a completely different and fully diagnosed cause, reported in §5.

Harness: `scripts/analysis/p05_resolution_sweep.py` (128 changed lines). Nothing else
touched. Nothing committed. Run-1 artefacts preserved under `p05_results/run1_invalid/`.

---

## 1. The fix, and the evidence it worked

`BLOCKER_arm_settling_2026-08-20.md` specified four steps. All four applied:

1. **Pin the arm every iteration** — `write_joint_state_to_sim(Q_PIN, QD_PIN)` at the top
   of each pose, so the rendered arm pose is constant rather than drifting.
2. **Settle to convergence and assert it** — 180 steps (3.00 s = 5·tau; run 1 used 12
   steps = 0.20 s), gated on **finite-differenced optical-origin motion**, never
   `data.joint_vel` (frozen non-zero at rest on this stack, so a velocity gate can never
   converge). The gate raises `SystemExit` rather than proceeding.
3. **Recompose the frames per pose, at render time**, after `sim.step()` + `scene.update()`.
   Placement keeps the settled frame; ground truth is derived from the state that actually
   produced the frame.
4. **Report `max |CAM_P_pose − CAM_P_plan|`** so the pinning is evidenced, not assumed.

Three independent measurements say the defect is fixed:

| quantity | run 1 | run 2 |
|---|---|---|
| frame motion after step 12 (the run-1 error, now measured directly) | ~13 mm / 2.4° *(inferred)* | **17.244 mm / 3.0806°** *(measured)* |
| `max \|CAM_P_pose − CAM_P_plan\|` over 1200 poses | not measured (frozen) | **0.1803 mm** |
| `pix_err_px` across resolutions | 4.23 → 19.36 px (grew linearly with width) | **0.712 → 0.785 px (flat)** |
| `err_uncorrected_mm` (§5.1 check, should sit near the 25 mm radius) | 51.8–59.8 mm | **20.3–24.3 mm** |
| centre→edge median growth | +3.83 to +4.59 mm | **−0.85 to +0.00 mm** |

The blocker *inferred* ~13 mm / 2.4° by solving observed pixel offsets for a rigid pose
error. The settling gate measures the frame directly and gets 17.2 mm / 3.08° — the same
phenomenon reached from the opposite direction. That is the cleanest confirmation available
that the diagnosis was right.

A fourth, unplanned confirmation: the on-axis figure poses (`fx_frac = fy_frac = 0`) now
sit **0.3859 mm off-axis at 0.5 m — identically at all six resolutions** (0.3852, 0.3858,
0.3859, 0.3861, 0.3859, 0.3859). Six independent measurements of the planning-frame vs
live-frame residual, agreeing to four decimals.

Runs are deterministic: all three produced byte-identical settling (17.244 mm / 3.0806°)
and drift (0.1803 mm), so the injection is the only variable across the three.

---

## 2. Headline — does each resolution clear `bench.BIAS_SPEC_M`?

**The spec and the metric are not the same quantity, and the answer depends on which you
use.** `bench.BIAS_SPEC_M = 0.02` is a **per-axis bias** budget. `analyse_p05.py`'s §10
compares it against the **3-D p95 error magnitude**, which is a strictly harder test.
Both readings, stated separately:

| resolution | det% | worst-axis **bias** (cm) | vs 2 cm/axis | 3-D floor p95 (cm) | vs 2 cm (strict) |
|---|---|---|---|---|---|
| 98×70 | 100.0% | **0.772** | PASS | **2.049** | **FALSIFIED** |
| 154×112 | 100.0% | 0.512 | PASS | 1.164 | pass |
| 224×168 | 100.0% | 0.460 | PASS | 0.850 | pass |
| 308×224 | 100.0% | 0.440 | PASS | 0.711 | pass |
| 448×322 | 100.0% | 0.430 | PASS | 0.630 | pass |
| 518×294 | 100.0% | 0.427 | PASS | 0.614 | pass |

* **Against the spec as literally written (per-axis bias ≤ 2 cm): all six clear it.**
  98×70 is the tightest at 0.772 cm, i.e. 39 % of budget.
* **Against the stricter 3-D p95 reading: 98×70 is FALSIFIED at 2.049 cm** — by 0.049 cm,
  a 2.5 % margin. Every other resolution clears with growing headroom.

98×70 is the **current training resolution** (`dual_piper_vision_env_cfg.py:88-89`). Under
either reading it is the marginal one, and under the stricter reading its geometric floor
alone consumes the whole budget before any real-world error is added.

Detection is 100 % permissive at every resolution and distance. Strict detection (the
deployed thresholds) is **62.6 % at 98×70** and ≥ 98.6 % everywhere else — an independent
reason 98×70 is the odd one out.

Read asymmetrically, as §2.1 requires: a floor above budget FALSIFIES; a floor below it
does NOT validate. GT target and GT camera pose are exact in sim, so real intrinsics error
(including the open 5.8 % `fx` defect), hand-eye error, ZED depth noise and detection error
on real texture are all excluded. **These are lower bounds.**

---

## 3. Bearing vs range — the decomposition P2 asked for

`p05_results/decompose_bearing_range.py` (new; does not touch the harness). Bearing is the
angle between the true and detected rays; range is the radial distance, reconstructed by
inverting `recover_optical` exactly. Cross-checked against the harness's independently
computed `err_mm` (a base-frame vector difference) over 7200 samples: **max disagreement
0.160 mm**.

| resolution | bearing med | bearing p95 | range med (mm) | range p95 (mm) |
|---|---|---|---|---|
| 98×70 | 0.9606° | 1.3887° | 3.230 | 12.100 |
| 154×112 | 0.6121° | 0.8493° | 3.041 | 6.182 |
| 224×168 | 0.4327° | 0.5794° | 3.747 | 5.434 |
| 308×224 | 0.3169° | 0.4322° | 4.321 | 5.468 |
| 448×322 | 0.2202° | 0.3266° | 4.861 | 5.723 |
| 518×294 | 0.1919° | 0.3009° | 5.008 | 5.833 |

**They move in opposite directions, and that is the finding.**

* **Bearing improves ∝ 1/width.** 0.9606° → 0.1919° is a factor 5.01 across a 5.29× width
  increase. Pure angular sampling density, exactly as expected.
* **Range gets WORSE with resolution**, 3.23 → 5.01 mm median. The range estimator is the
  median depth over the eroded mask; as the mask grows (5.4 → 349.9 core px) it samples a
  wider annulus of a *curved* surface, so the median sits progressively further from the
  near-surface point the correction assumes. The bias is positive (over-estimated range)
  and resolution-independent in the limit — `bias_z` saturates at **4.27–4.40 mm** from
  308×224 onward while `bias_x`/`bias_y` fall to ~0.
* **Consequence: the 3-D floor saturates at ~5.5 mm beyond 308×224.** Paired per-pose
  deltas confirm it — 308×224 vs 518×294 is +0.08 ± 0.04 mm and 448×322 is −0.04 ± 0.02 mm,
  i.e. statistically indistinguishable. **More pixels past ~308×224 buy nothing**, because
  the binding term stops being bearing and becomes range.

This is the operationally useful result: if the range term is left as-is, resolution above
~308×224 is wasted. If range accuracy matters, the fix is the **estimator** (how depth is
reduced over the mask), not more pixels.

---

## 4. Negative control — can the instrument see a known injected error?

Both controls re-run with the fixed harness, full 1200 poses each.

| | injected | recovered @98×70 | recovered @518×294 | ratio range |
|---|---|---|---|---|
| rot 1.0° | 10.400 mm | 19.453 ± 0.429 | 12.917 ± 0.225 | 1.24 – 1.87 |
| trans 5.0 mm | 5.000 mm | 15.144 ± 0.287 | 7.885 ± 0.120 | 1.58 – 3.03 |

**The instrument responds to both injections at every resolution** — every CI is far from
zero, and run 1's absurd ratios (5.5–12.1) are gone. But:

**The pre-registered FLATNESS gate FAILS on both** (spread 44.0 % and 72.3 % of mean).
Not adjusted, per rule 1. The cause is understood: `recovered_injected_mm` is the magnitude
of the *vector sum* of the injection and the pipeline's own error, and at 98×70 that error
(11.4 mm) exceeds both injections. A quantity that contains a resolution-dependent term
cannot be flat. The gate implicitly assumed the injection dominates the pipeline error; at
the low end it does not.

**What does validate cleanly is the residual.** After accounting for the injection, the
recovered pipeline error reproduces the main sweep's own floor — under two structurally
different perturbations:

| resolution | main sweep median | rot-control residual | trans-control residual | \|rot − trans\| |
|---|---|---|---|---|
| 98×70 | 10.375 | 11.441 | 11.384 | **0.057** |
| 154×112 | 7.077 | 7.384 | 7.391 | **0.007** |
| 224×168 | 5.837 | 5.907 | 5.891 | **0.016** |
| 308×224 | 5.502 | 5.352 | 5.353 | **0.001** |
| 448×322 | 5.461 | 5.247 | 5.228 | **0.019** |
| 518×294 | 5.463 | 5.286 | 5.273 | **0.013** |

A pure rotation and a pure translation, injected into the render path only, recover the
same underlying pipeline error to **0.001–0.057 mm** and reproduce the main sweep to ~1 mm.
That is strong evidence the instrument measures what it claims.

**Verdict on trustworthiness: the instrument demonstrably detects a 1° / 5 mm mount error,
and its residual is independently reproducible under two different injections — but the
control's own pre-registered flatness criterion is NOT met, so by the project's rules the
recovery magnitude is not quotable as calibrated.** The criterion, not the instrument,
looks like the thing that is wrong; that is a decision to re-pre-register, not one to make
after seeing the data.

---

## 5. The §6 gate still FLAGS — and the criterion is falsified, not the pipeline

Every cell is still flagged (meas/pred 2.16× at 98×70 to 31.86× at 518×294, down from
11.67×–280.34×). Per §6, **an unflagged sweep is a precondition for concluding anything**,
so §2 and §3 above are formally provisional.

The cause is now measured. The pre-registered floor is
`floor_pred = (Z / f_px) / sqrt(n_mask)` — the standard result that the centroid of **N
independent noisy samples** has standard error `pixel / sqrt(N)`:

| resolution | n_mask @0.5 m | predicted px = 1/√N | measured px | ratio |
|---|---|---|---|---|
| 98×70 | 9.25 | 0.3288 | 0.7125 | 2.17 |
| 154×112 | 22.83 | 0.2093 | 0.7091 | 3.39 |
| 224×168 | 48.30 | 0.1439 | 0.7179 | 4.99 |
| 308×224 | 91.32 | 0.1046 | 0.7306 | 6.98 |
| 448×322 | 193.21 | 0.0719 | 0.7649 | 10.63 |
| 518×294 | 258.31 | 0.0622 | 0.7848 | 12.61 |

**The model predicts a 5.3× fall; the measurement is flat at ~0.71–0.78 px, slightly
rising.** The 1/√N law requires independent per-pixel noise to average down. This study
mandates `--antialiasing Off` (correctly — DLSS would resample the very variable under
study), so the rendered disk is a **hard binary mask**: every edge pixel is deterministically
in or out, there is no per-pixel noise, and centroid error is set by the disk's sub-pixel
phase against the grid — which is O(0.7 px) regardless of disk size.

So the §6 predicted floor is **falsified as a model of this pipeline**. It was written
before any data existed (correctly) and it is wrong (also a legitimate outcome). Rule 1
says: say so and stop. **I have not adjusted it.** Note the flag ratio grows with
resolution in run 2 *because the prediction keeps falling while the truth is flat* — the
opposite mechanism from run 1, where the truth was inflated by a constant pose error.

**Decision owed (yours, not mine):** re-pre-register a floor model appropriate to a
hard-edged mask with AA off — a constant ~0.7 px centroid term plus the depth term — and
re-flag against that. Until then §2 and §3 stand as measurements with the gate unmet.

---

## 6. Scope

* **Changed:** `p05_resolution_sweep.py` (settling gate, per-pose recomposition, pinning,
  drift report — 128 lines); `analyse_p05.py` now imports `BIAS_SPEC_M` from
  `perception/bench.py` instead of restating 2.0 cm.
* **Added:** `p05_results/decompose_bearing_range.py`; this handoff;
  `p05_results/run1_invalid/` (run-1 CSVs + logs, preserved as evidence).
* **Regenerated:** `p05_resolution_sweep.csv`, `p05_control_rot1deg.csv`,
  `p05_control_trans5mm.csv` (14400 rows each), 18 frame triples in `p05_results/frames/`.
* **Unchanged:** every training constant, env cfg, reward, checkpoint and policy. No
  training run. Nothing committed.
* Offline tests still green: `test_p05_resolution_geometry.py` 32 passed.

## 7. Open, not addressed here

1. The §6 floor model (§5) — needs re-pre-registration before a formal verdict.
2. The range term (§3) — the depth-median-over-eroded-mask estimator is the binding error
   above 308×224 and is a fixable estimator problem, not a resolution problem.
3. The control flatness criterion (§4) — assumes the injection dominates the pipeline error.
4. Carried from P1: the 13-way mount-constant duplication, the 0.15 m prior-frame mismatch,
   and the real ZED's 5.8 % `fx` defect, which bounds any sim→real transfer of these numbers.
