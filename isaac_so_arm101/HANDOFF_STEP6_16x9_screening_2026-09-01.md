# STEP 6 — small 16:9 resolution screening, at the derived effective FOV

**Scope kept.** No live camera config touched, no retraining, no P4 dataset generation.
The only source change is two opt-in CLI flags on the P0.5 instrument
(`--half-fov-deg`, `--resolutions`); every pinned constant still reads `55.0` and
`RESOLUTIONS[1] == (154, 112)` from source, so the tripwires that guard them are intact
(`perception/tests`: **150 passed**). Nothing committed.

**Compute spent:** two 384-pose runs, ~50 s of measurement each. P2 spent 1200 poses x 6
cameras x 3 runs.

---

## 0. What was run

| | |
|---|---|
| instrument | `scripts/analysis/p05_resolution_sweep.py` (the P2 harness, unmodified logic) |
| field | **52.640 deg horizontal half-FOV** = `atan((480/2)/183.23)`, the real ZED's derived effective field (`P4_VALIDATION_RESULTS_2026-08-31.md` §, `P4_ASPECT_RATIO_FINDINGS_2026-09-01.md` §3) |
| resolutions | `154x112` (current reference), `176x99` (equal budget, exact 16:9), `224x126` (higher-res 16:9) — all three rendered **from one physics state**, so the comparison is paired per pose |
| runs | **A** at 52.640 deg (the screening result) and **B** at the pinned 55.000 deg — same three widths, same seed, same N. B is the **fx control**: it changes only the field, so "raise fx by narrowing the field" and "raise fx by adding pixels" can be compared inside one session |
| N | 32 poses per (distance x region) cell = **384 poses**, 3 distances (0.30/0.50/0.75 m) x 4 image regions, seed 20260820 |
| settling | the corrected procedure: pin every iteration, 180 steps = 3.00 s, finite-differenced convergence gate, frames recomposed at render time |
| antialiasing | `Off`, verified via carb readback |
| outputs | `p05_results/step6_screen_fov5264.csv`, `..._fov5500.csv`, `step6_screen_report.txt`, `step6_screen_analyse.py` |

Settling reproduced P2 **bit for bit** — step-12->converged `17.244 mm / 3.0806 deg`,
tail `0.01772 mm/step`, sweep drift `max |CAM_P_pose - CAM_P_plan| = 0.1803 mm`. Same
numbers as the P2 run 2 log, which is the cheapest available check that the harness is
the same instrument.

---

## 1. Comparison table — 52.640 deg, N = 384 per resolution

| resolution | aspect | pixels | fx (px) | v half-FOV | det% | **3-D med** | **3-D p95** | **bear med** | **bear p95** | **rng med** | **rng p95** | **pixel bias (du, dv)** | \|bias\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **154x112** *(ref)* | 1.375 | 17.2k | 58.79 | 43.61 deg | 100.0 | **3.235** | **4.394** | 0.1096 deg | 0.2182 deg | **2.932** | **4.295** | (-0.0058, +0.0029) | 0.0065 |
| **176x99** | **1.778** | 17.4k | 67.18 | **36.38 deg** | 100.0 | 3.508 | 4.612 | 0.0942 deg | 0.2157 deg | 3.315 | 4.520 | (+0.0095, +0.0081) | 0.0125 |
| **224x126** | **1.778** | 28.2k | 85.51 | **36.38 deg** | 100.0 | 3.821 | 4.927 | **0.0764 deg** | **0.2051 deg** | 3.684 | 4.903 | (+0.0020, +0.0175) | 0.0176 |

3-D and range in mm; bearing in degrees; pixel bias is the signed mean of
`(u_det - u_true, v_det - v_true)`.

### Run B — the fx control, same three widths at the pinned 55.000 deg

| resolution | fx (px) | det% | 3-D med | 3-D p95 | bear med | bear p95 | rng med | rng p95 | \|bias\| |
|---|---|---|---|---|---|---|---|---|---|
| 154x112 | 53.92 | 100.0 | 3.138 | 4.477 | 0.1219 deg | 0.2416 deg | 2.681 | 4.306 | 0.0048 |
| 176x99 | 61.62 | 100.0 | 3.239 | 4.449 | 0.1120 deg | 0.2306 deg | 2.865 | 4.319 | 0.0078 |
| 224x126 | 78.42 | 100.0 | 3.634 | 4.765 | 0.0859 deg | 0.2033 deg | 3.501 | 4.733 | 0.0104 |

**Runtime.** Measurement is ~50 s per run wall clock (app launch + settle + 384 poses).
The sweep itself is **26.8 s / 384 poses = 70 ms per pose** for all three cameras, of
which one shared `sim.render()` is 8.14 ms and the three readbacks are 2.13 / 1.77 /
1.71 ms (154x112 / 176x99 / 224x126). **Readback cost does not separate these three** —
it is fixed overhead at this scale, and 224x126 is not measurably more expensive to
render than 154x112 despite 1.64x the pixels. Resolution is not a throughput decision
here.

### Paired per-pose deltas (same pose, same frame, only the pixel grid differs)

| pair | delta 3-D (mm) | |
|---|---|---|
| `176x99` - `154x112` | **+0.241 +- 0.097** | significant |
| `224x126` - `154x112` | **+0.599 +- 0.093** | significant |
| `224x126` - `176x99` | **+0.358 +- 0.078** | significant |

95% CI, n = 384. The differences are real, and they are **small in absolute terms**:
the whole spread across the three candidates is 0.6 mm against a 20 mm/axis budget.

### Against the pre-registered P3 gates (`test_labels.py`)

All three PASS all five, with margin:

| gate | limit | 154x112 | 176x99 | 224x126 |
|---|---|---|---|---|
| G1 3-D p95 | <= 6.690 mm | 4.394 | 4.612 | 4.927 |
| G2 3-D med | <= 4.739 mm | 3.235 | 3.508 | 3.821 |
| G3 bearing p95 | <= 0.3722 deg | 0.2182 | 0.2157 | 0.2051 |
| G4 range p95 | <= 6.444 mm | 4.295 | 4.520 | 4.903 |
| G5 mean pixel bias | <= 0.15 px | 0.0065 | 0.0125 | 0.0176 |

**Nothing here falsifies any candidate.** Per P0.5's own asymmetry rule that is also not
a validation: GT target and GT camera pose are exact in sim, the mount cancels, so these
are lower bounds excluding real intrinsics error, hand-eye error and ZED depth noise.

---

## 2. Is the fx prediction supported? **YES — strongly.**

### The prediction, stated as something that could fail

P2 measured, at a fixed 55 deg field over six widths, that bearing error falls as ~1/fx
while range error **rises** with fx, so the 3-D floor is a crossing, not a plateau. The
prediction under test is that those curves are functions of **`fx` alone**:

    fx = W / (2 tan(half_fov))

If true, the two routes to a given fx are interchangeable, and a width-`W` camera at
52.640 deg must reproduce the 55 deg curve read at **its fx**, not at its width. The two
readings differ by 9% of fx, which is 2-3x the screening noise — so the test has teeth.

The **null** it must beat: "width alone sets the error", under which narrowing the field
would change nothing and the measurement would land on the curve read at `W`.

### The ruler, and the check that N = 384 is enough

P2's own `154x112` cell (N = 1200) resampled down to N = 384, 400 draws; the 95th
percentile of relative deviation is the band inside which a screening difference is not a
difference: 3-D med +-3.64%, 3-D p95 +-3.50%, bearing med +-7.42%, bearing p95 +-6.80%,
range med +-5.83%, range p95 +-3.81%.

Run B provides the empirical version of the same ruler. Its `154x112` cell is the
**identical camera** P2 measured at 100/cell, run again at 32/cell weeks later:

| | screening (N=384) | P2 (N=1200) | delta |
|---|---|---|---|
| 3-D med | 3.1380 | 3.1598 mm | -0.69% |
| 3-D p95 | 4.4771 | 4.4600 mm | +0.38% |
| bearing med | 0.1219 | 0.1214 deg | +0.46% |
| bearing p95 | 0.2416 | 0.2481 deg | -2.63% |
| range med | 2.6809 | 2.7597 mm | -2.86% |
| range p95 | 4.3064 | 4.2956 mm | +0.25% |

**Worst statistic reproduces to 2.9%.** The screening N is adequate for the 0.24-0.60 mm
effects it is being asked to resolve, and the instrument has not drifted since P2.

### The result

**17 of 18 statistics land inside the noise band of the fx prediction. 15 of 18 are
closer to the fx prediction than to the width-only null.**

| resolution | fx | metric | measured | pred at fx | err | null at W | err |
|---|---|---|---|---|---|---|---|
| 154x112 | 58.79 | 3-D med | 3.2346 | 3.2669 | **-0.99%** | 3.1598 | +2.37% |
| | | 3-D p95 | 4.3941 | 4.5347 | -3.10% | 4.4600 | -1.48% |
| | | bearing med | 0.1096 | 0.1118 | **-1.94%** | 0.1214 | -9.72% |
| | | bearing p95 | 0.2182 | 0.2385 | -8.53% | 0.2481 | -12.06% |
| | | range med | 2.9316 | 2.9124 | **+0.66%** | 2.7597 | +6.23% |
| | | range p95 | 4.2951 | 4.3954 | -2.28% | 4.2956 | -0.01% |
| 176x99 | 67.18 | 3-D med | 3.5084 | 3.4395 | **+2.01%** | 3.3267 | +5.46% |
| | | 3-D p95 | 4.6120 | 4.6524 | -0.87% | 4.5758 | +0.79% |
| | | bearing med | 0.0942 | 0.0984 | **-4.19%** | 0.1068 | -11.79% |
| | | bearing p95 | 0.2157 | 0.2245 | **-3.91%** | 0.2335 | -7.62% |
| | | range med | 3.3154 | 3.1649 | **+4.76%** | 2.9990 | +10.55% |
| | | range p95 | 4.5201 | 4.5542 | **-0.75%** | 4.4507 | +1.56% |
| 224x126 | 85.51 | 3-D med | 3.8212 | 3.7962 | **+0.66%** | 3.6508 | +4.67% |
| | | 3-D p95 | 4.9273 | 4.9111 | **+0.33%** | 4.7927 | +2.81% |
| | | bearing med | 0.0764 | 0.0797 | **-4.24%** | 0.0848 | -10.00% |
| | | bearing p95 | 0.2051 | 0.2061 | **-0.52%** | 0.2092 | -1.99% |
| | | range med | 3.6842 | 3.6421 | **+1.16%** | 3.4848 | +5.72% |
| | | range p95 | 4.9032 | 4.8719 | **+0.64%** | 4.7453 | +3.33% |

The single miss is `154x112` bearing p95 (-8.53% against a +-6.80% band) — and the null
is worse there (-12.06%), so it is not evidence for the null. The three rows where the
null "wins" (3-D p95, range p95 at 154x112; 3-D p95 at 176x99) are rows where the two
predictions differ by under 2% and the test cannot separate them; they are ties, not
counter-evidence.

### The within-session version, with P2 removed entirely

Runs A and B differ in exactly one thing — the field — so run A can be predicted from run
B's own three-point curve with nothing from P2 entering. **14 of 18 statistics land
inside the band.** The four misses are all at `176x99` and all marginal (3-D med +3.94%
vs +-3.64%, bearing med -7.46% vs +-7.42%, range med +7.68% vs +-5.83%, bearing p95 at
`154x112` -6.92% vs +-6.80%), with mixed signs — the signature of reading a 3-point curve
across its widest bracket (fx 61.6 -> 78.4), not of a systematic model failure. The
6-point P2 curve, which does not have that gap, scores 17/18.

### Read the sign, not just the fit

The prediction is directional, and the direction holds at **every width**, comparing run B
to run A (fx +9.0%, no pixel count changed):

| width | bearing med | range med | 3-D med |
|---|---|---|---|
| 154x112 | 0.1219 -> 0.1096 (**-10.1%**) | 2.681 -> 2.932 (**+9.4%**) | 3.138 -> 3.235 (+3.1%) |
| 176x99 | 0.1120 -> 0.0942 (**-15.8%**) | 2.865 -> 3.315 (**+15.7%**) | 3.239 -> 3.508 (+8.3%) |
| 224x126 | 0.0859 -> 0.0764 (**-11.1%**) | 3.501 -> 3.684 (**+5.2%**) | 3.634 -> 3.821 (+5.2%) |

Bearing improves, range degrades, 3-D gets worse on net — the P2 crossing, reproduced by
a route that changed no pixel count at all. That is the strongest single piece of
evidence here, because a width-only account of the error predicts **no change at all** in
this table.

### Aspect does not shift the curve — measured directly

Run B's `224x126` is a 16:9 camera with **exactly** the fx of P2's 4:3 `224x168`
(78.423 px both), 25% fewer rows. If aspect mattered beyond fx, this is where it would
show:

| | 224x126 (16:9) | 224x168 (4:3) | delta | |
|---|---|---|---|---|
| 3-D med | 3.6339 | 3.6508 mm | -0.46% | within noise |
| 3-D p95 | 4.7649 | 4.7927 mm | -0.58% | within noise |
| bearing med | 0.0859 | 0.0848 deg | +1.29% | within noise |
| bearing p95 | 0.2033 | 0.2092 deg | -2.81% | within noise |
| range med | 3.5014 | 3.4848 mm | +0.47% | within noise |
| range p95 | 4.7330 | 4.7453 mm | -0.26% | within noise |

**All six inside the band. Going 16:9 costs nothing beyond what it does to `fx`.** The
aspect question therefore reduces entirely to the fx question, which is the single most
useful thing this screening establishes.

The same conclusion falls out of P2's existing data at no cost: P2's own candidate set was not one aspect — `518x294` is
1.762 while the other five are 1.33-1.40. Fitted on the 1.33-1.40 points only and
extrapolated to its fx, `518x294` lands within **-1.15% to +4.24%** on all six
statistics, inside the band — a second, independent confirmation. Both are consistent
with the `P4_ASPECT_RATIO_FINDINGS` §3 result that aspect costs wasted pixels, not
millimetres.

### What the prediction implies, and it is not "more pixels"

`fx = W / (2 tan(half_fov))` with the field now fixed at 52.640 deg means the P2 optimum
is an **fx**, not a width. The P2 crossing sits near fx ~= 54; at 52.640 deg the current
`154x112` already has fx = 58.79, i.e. **the reference resolution is already past the
crossing** once the field is corrected. Every candidate in this screening is on the
range-dominated side, and that is exactly why 3-D error rises monotonically across all
three.

---

## 3. ONE candidate for full-resolution validation: **`176x99`**

| | |
|---|---|
| **why not `224x126`** | worst on every 3-D statistic (+0.599 +- 0.093 mm vs the reference, paired), 1.64x the pixel budget, and its only wins — bearing med/p95 — are 0.018 deg and 0.011 deg, which at 0.5 m is ~0.15 mm. It pays 11k extra pixels per frame to move the binding term the wrong way. |
| **why not "keep `154x112`"** | it is not 16:9, so it cannot answer the question the step was asked; and at the corrected field its vertical half-field is 43.61 deg against the real ZED's 36.38 deg — the shape mismatch that motivated the step is still there. |
| **why `176x99`** | (1) **equal pixel budget** — 17 424 vs 17 248, +1.0%, so nothing downstream is re-sized; (2) it reproduces the real ZED's frustum **in both axes exactly**: 52.640 deg h x **36.382 deg** v against the rig's measured 52.640 x 36.382 — `176/99 = 480/270` identically, so scale-to-width padding drops to **zero wasted pixels** and `r = f_true/f_sim = 1.0000`; (3) its 3-D cost against the reference is **+0.241 +- 0.097 mm**, ~5% of the 4.5 mm floor and ~1% of the 20 mm budget; (4) it improves **both** bearing statistics against the reference (0.1096 -> 0.0942 deg median, 0.2182 -> 0.2157 deg p95) for a range cost of 0.38 mm, where `224x126` buys 0.018 deg more bearing for 0.37 mm more range — a strictly worse exchange; (5) at the far standoff (0.75 m), where bearing binds hardest, it is already the **best** of the three on 3-D p95 (4.094 vs 4.164 and 4.285 mm). |

### Two things the full measurement must settle, flagged now

1. **`176x99` is not DINOv2-patch-divisible.** `176/14 = 12.57`, `99/14 = 7.07`; the
   default candidate set was chosen for 14-px divisibility. The screening instrument does
   not care (no network is involved), but a resolution adopted for training does. The
   nearest exact-16:9 *and* 14-divisible option is `224x126` (16x9 patches) — which this
   screening ranks worst. **The patch grid and the geometry now disagree, and that is a
   decision, not a measurement.** If patch divisibility is hard, the honest reading of
   this screening is that the geometry argues for going *narrower*, not wider (see 2).
2. **The optimum may be below all three candidates.** The fx prediction, if it holds,
   says the crossing is near fx ~= 54, which at 52.640 deg is **W ~= 141**. Every
   candidate screened here is above it. A full measurement that only compares these three
   will find `154x112` best and stop; one that adds a 16:9 point *below* the reference —
   `144x81` (fx 54.97) is the natural probe — can actually locate the optimum. I did not
   run it because it is outside the three the step named.

### The caveat that could invert this ranking

The ranking is driven by the **range** term, and P2 §7 already recorded that this term is
a fixable **estimator** problem, not a resolution problem: it is the median depth over an
eroded mask sampling a wider annulus of a curved surface as the mask grows, and the
P0.5/P4 finding is that shrinking the depth-reduction neighbourhood fixes it (~39x
better) rather than adding a shape model. **If that fix lands, range stops rising with fx
and the ranking inverts to "more fx is strictly better", making `224x126` the winner.**
So the recommendation of `176x99` is correct under the estimator as it stands today, and
should be re-read if the depth reduction is changed first. Ordering the estimator fix
before the resolution decision would be cheaper than measuring twice.

---

## 4. Scope and provenance

* **Changed:** `scripts/analysis/p05_resolution_sweep.py` — two opt-in flags
  (`--half-fov-deg`, `--resolutions`), a `half_fov_deg` column in the CSV, and the two
  header prints. Defaults reproduce P2 exactly. The pinned literals `HALF_FOV_DEG = 55.0`
  and `RESOLUTIONS = [...]` are deliberately **not** edited, because `test_labels.py` and
  `test_p05_resolution_geometry.py` read them out of this source file.
* **Added:** `p05_results/step6_screen_analyse.py`, `p05_results/step6_screen_report.txt`,
  `p05_results/step6_screen_fov5264.csv`, `p05_results/step6_screen_fov5500.csv`,
  the two run logs, and this handoff.
* **Unchanged:** every camera config, `labels.py`, `dual_piper_vision_env_cfg.py`, every
  training constant, every checkpoint. No training run. No dataset generated. Nothing
  committed.
* **Tests:** `perception/tests` 150 passed after the change.

### Harness note worth recording

Run A completed its measurement in ~50 s and then sat inside `simulation_app.close()` at
~166% CPU for **over 9 minutes** without exiting; it was terminated and run B launched
separately, which is why the two runs are not one script. The data is complete and
unaffected — the CSV, the drift report and the cell count are all printed before teardown
— and run B reproduced run A's settling and drift numbers exactly, so nothing was lost.
But **anything that chains P0.5 runs sequentially on process exit will stall.** Chain on
the CSV appearing instead.
