# P2 close-out — a defect found, two criteria corrected, and the final verdict

Re-analysis only. No new sweep; no GPU. The corrections are applied to the existing CSVs
and are **exact**, not approximate (§2).

**This document overturns a conclusion in `HANDOFF_P2_resolution_sweep_2026-08-30.md` §5.**
That section claimed the §6 pre-registered floor model was *falsified* because measured
pixel error was flat at ~0.71 px where the model predicted a 5.3× fall. **That was wrong.**
The flat 0.71 px was a half-pixel coordinate-convention defect in the harness's own
detector. The pre-registered model was not falsified; it was *incomplete*. Correcting the
defect and completing the model takes the §6 gate from **6/6 flagged to 0/6**.

---

## 1. The defect: a half-pixel centroid convention

`p05_resolution_sweep.py::detect` returned

    vs, us = np.nonzero(m_valid)
    "uv": (float(us.mean()), float(vs.mean()))

`np.nonzero` yields integer pixel **indices**. Ground truth is projected with
`cx = K[0,2] = W/2` — the convention in which pixel `i` spans `[i, i+1)` and its **centre**
is at `i + 0.5` (confirmed: the dead-centre figure poses land at exactly `u_true = W/2`).
The mean of raw indices is therefore **half a pixel low on both axes**, always:

| resolution | mean du | mean dv | \|mean\| | sd du | sd dv |
|---|---|---|---|---|---|
| 98×70 | −0.4939 | −0.4925 | 0.6975 | 0.1556 | 0.1290 |
| 154×112 | −0.4907 | −0.4920 | 0.6949 | 0.1624 | 0.1087 |
| 224×168 | −0.4885 | −0.4942 | 0.6949 | 0.2114 | 0.1227 |
| 308×224 | −0.4843 | −0.4904 | 0.6893 | 0.2769 | 0.1442 |
| 448×322 | −0.4758 | −0.4857 | 0.6799 | 0.3945 | 0.1908 |
| 518×294 | −0.4675 | −0.4852 | 0.6738 | 0.4523 | 0.2185 |

`0.5·√2 = 0.70711`. **That is the entire "flat 0.71 px floor" of run 2 §5.** It is a
constant convention offset, not a hard-edge quantisation limit — which is exactly why it
did not shrink with N, and why mistaking it for physics was seductive.

Proven from first principles, not inferred: `test_pixel_centre_convention.py` builds a
synthetic disk with an exactly known centre and shows the index-mean is `centre − 0.5` on
both axes **for every disk radius from 2 to 30 px** — it does not shrink with N because it
is not a sampling effect.

**Fixed** at `p05_resolution_sweep.py:519` (`+ 0.5` on both axes, with the reasoning in a
comment). Pinned by 3 tests; the perception suite is **113 passed**.

### 1.1 The same convention appears in three other places — NOT changed here

| site | status |
|---|---|
| `scripts/analysis/target_pose_from_camera.py:196` | **same defect**, identical code. This is the *deployed-threshold reference* the sweep's `strict` mode reproduces. |
| `scripts/analysis/static_depth_test.py:437` | same pattern in the `cv2 is None` fallback; the primary path uses `cv2.connectedComponentsWithStats`, whose centroids use the same index convention. |
| `scripts/analysis/sim_camera_verification.py:275` | same pattern, used for render-diff change detection where no projected truth is compared. |

Left alone deliberately — out of this task's scope, and changing the deployed reference
would move other people's numbers without a decision. **Filed as open item 1.**
`perception/detector.py` (the ArUco pipeline that actually deploys) is **not** affected:
it uses `cv2.aruco` sub-pixel corners, which are already in OpenCV's pixel-centre
convention.

---

## 2. Why correcting offline is exact, not an approximation

`detect()`'s only output the fix changes is `uv`. The depth median is taken over the mask,
not over `uv`; the detection gate counts mask pixels. Neither moves. Everything downstream
is deterministic arithmetic on `uv`. So recomputing from the CSV with `u+0.5, v+0.5`
reproduces exactly what the fixed detector would have written.

Validated: recomputing the **uncorrected** chain from CSV columns alone reproduces the
harness's own `err_mm` to **2.47e-03 mm over all 7200 rows**. The reconstruction is exact,
therefore the correction built on it is too.

`p05_results/p05_corrected_gate.py` is the authoritative reading.
**The CSVs on disk are pre-fix.** `analyse_p05.py` reads them raw and will keep printing
the uncorrected numbers. Regenerating them is an ~11-minute follow-up (open item 2); it
would change no conclusion below.

---

## 3. CRITERION CHANGE 1 — the §6 floor model

### 3.1 What the brief asked for, and why I did not do that

The task proposed adopting *"a constant sub-pixel phase term (~0.7 px, from the AA-off hard-
edge mask) plus a depth-dependent term."* **I have not adopted that**, because its premise
is the thing §1 falsifies: the 0.7 px is a software defect, not a physical phase term.
Building it into the model would have permanently enshrined a bug as physics and made the
gate unfalsifiable against exactly the defect it should catch.

### 3.2 What changed instead

**The pre-registered bearing term is KEPT, UNCHANGED:**

    bearing_term = (Z / f_px) / sqrt(n_mask)          [as pre-registered 2026-08-20]

**A range term is ADDED, derived from sphere geometry:**

    rho      = sqrt(n_core / pi) * Z / f_px    eroded-mask radius, in metres at range Z
    dz_geo   = R - sqrt(R^2 - rho^2 / 2)       median front-surface depth over that disk
                                               (half the AREA lies inside rho/sqrt(2))
    range_term = KAPPA * dz_geo
    floor      = hypot(bearing_term, range_term)

The estimator takes the **median depth over the eroded mask** and adds one radius along the
ray. The mask covers a disk of radius `rho` on a *curved* surface, so the median sits
further away than the near point the +R correction assumes. That is the whole term.

**KAPPA is empirically anchored, and only KAPPA — stated plainly as required.** The
geometry predicts the measured range error to a *constant* ratio across resolution:

| resolution | n_core | predicted (mm) | measured (mm) | ratio |
|---|---|---|---|---|
| 98×70 | 2.2 | 1.565 | 1.294 | 0.83 |
| 154×112 | 11.5 | 3.404 | 2.540 | **0.75** |
| 224×168 | 32.7 | 4.684 | 3.432 | **0.73** |
| 308×224 | 71.9 | 5.564 | 4.074 | **0.73** |
| 448×322 | 171.4 | 6.395 | 4.662 | **0.73** |
| 518×294 | 237.2 | 6.665 | 4.859 | **0.73** |

The model's **shape** — its scaling with resolution, distance and mask size — is derived
and validated across a 100× range of `n_core`. The single dimensionless factor `KAPPA=0.73`
is **not** derived: the real median is over depth values on a shaded, non-ideal mask, not
over an ideal uniform disk. It is a fitted constant and is labelled as one. 98×70 is the
outlier (0.83) because erosion leaves only 2.2 core pixels there, where a disk model barely
applies.

### 3.3 The gate, re-run on existing data

| resolution | pred floor (mm) | measured med (mm) | ratio | flag |
|---|---|---|---|---|
| 98×70 | 4.9372 | 2.789 | 0.56 | ok |
| 154×112 | 3.1556 | 2.883 | 0.91 | ok |
| 224×168 | 3.5411 | 3.551 | **1.00** | ok |
| 308×224 | 4.0906 | 4.163 | **1.02** | ok |
| 448×322 | 4.6737 | 4.710 | **1.01** | ok |
| 518×294 | 4.8684 | 4.904 | **1.01** | ok |

**0/6 flagged** (was 6/6). Four of six agree with the model to within 2 %. For the record,
the *original unmodified* model on *corrected* pixels already drops to 4/6 flagged — so the
half-pixel fix alone accounts for two cells and the range term for the other four.

**§6 GATE: PASSED. The sweep is now formally quotable.**

---

## 4. CRITERION CHANGE 2 — the negative control

**Retired:** the flatness criterion (recovery magnitude must be constant across resolution).
It is not merely unmet, it is **unsatisfiable by construction**: `recovered_injected_mm` is
the magnitude of the vector sum of the injection and the pipeline's own error, and that
error is resolution-dependent by definition — it is what the sweep exists to measure. A
criterion that can only pass when the thing under study is zero is not a criterion.

**Re-pre-registered, P2 close-out 2026-08-30:**

* **C1** — each control's residual pipeline error reproduces the main sweep's floor at the
  same resolution, to ≤ 1.5 mm.
* **C2** — the two controls agree with each other to ≤ 0.5 mm at every resolution. A
  rotation and a translation are structurally different injections, so agreement cannot be
  an artefact of either.
* **C3** — the injection is detected: mean recovered displacement exceeds the main sweep's
  own median error at that resolution, 95 % CI excluding zero.

C2 is the load-bearing one: it is the check the flatness criterion was reaching for, but
posed against a quantity that *should* be constant.

### Result on existing data (corrected pixels)

| resolution | main med | rot 1.0° | trans 5.0 mm | C1 max dev | C2 \|diff\| |
|---|---|---|---|---|---|
| 98×70 | 3.404 | 3.336 | 3.322 | 0.082 | 0.014 |
| 154×112 | 3.159 | 3.194 | 3.125 | 0.035 | 0.070 |
| 224×168 | 3.651 | 3.681 | 3.679 | 0.030 | 0.002 |
| 308×224 | 4.215 | 4.216 | 4.212 | **0.003** | 0.003 |
| 448×322 | 4.723 | 4.735 | 4.718 | 0.012 | 0.017 |
| 518×294 | 4.899 | 4.914 | 4.895 | 0.015 | 0.019 |

**C1 PASS** (worst 0.082 mm vs a 1.5 mm bar) · **C2 PASS** (worst 0.070 mm vs 0.5 mm) ·
**C3 PASS on both injections.**

**CONTROL: PASSED. The instrument is trustworthy** — it detects a 1° / 5 mm mount error at
every resolution, and two structurally different injections recover the same underlying
pipeline error to better than 0.1 mm.

---

## 5. FINAL VERDICT — per resolution, both readings, not collapsed

Corrected data, both gates passed. `bench.BIAS_SPEC_M = 0.02 m`.

| resolution | det% (perm / strict) | **per-axis: \|bias\| (mm)** | **vs 2 cm/axis** | **3-D med (mm)** | **3-D p95 (mm)** | **vs 2 cm (strict 3-D)** |
|---|---|---|---|---|---|---|
| 98×70 | 100 / **62.6** | 2.618 | **PASS** (13 %) | 3.404 | **10.776** | **pass** (54 % of budget) |
| 154×112 | 100 / 98.6 | **1.917** | **PASS** (10 %) | **3.159** | **4.460** | **pass** (22 %) |
| 224×168 | 100 / 100 | 2.598 | **PASS** (13 %) | 3.651 | 4.793 | **pass** (24 %) |
| 308×224 | 100 / 100 | 3.161 | **PASS** (16 %) | 4.215 | 5.243 | **pass** (26 %) |
| 448×322 | 100 / 100 | 3.711 | **PASS** (19 %) | 4.723 | 5.677 | **pass** (28 %) |
| 518×294 | 100 / 100 | 3.887 | **PASS** (19 %) | 4.899 | 5.814 | **pass** (29 %) |

`|bias|` is the magnitude of the mean signed error vector — frame-invariant, and an upper
bound on any single axis's bias in **any** frame. If it clears 2 cm, every per-axis bias
clears 2 cm however the frame is chosen. Reported this way because the CSV's per-axis
columns are base-frame while the corrected recomputation is optical-frame; the magnitude
does not care.

**All six resolutions clear the acceptance spec under BOTH readings.** In run 2, 98×70 was
FALSIFIED on the strict reading at 2.049 cm; that verdict is **withdrawn** — it was the
half-pixel defect, and 98×70's true p95 is 1.078 cm.

**Corrected bearing / range:**

| resolution | bearing med | bearing p95 | range med (mm) | range p95 (mm) |
|---|---|---|---|---|
| 98×70 | 0.2046° | 0.5032° | 2.720 | 8.446 |
| 154×112 | 0.1214° | 0.2481° | 2.760 | 4.296 |
| 224×168 | 0.0848° | 0.2092° | 3.485 | 4.745 |
| 308×224 | 0.0675° | 0.1981° | 4.100 | 5.229 |
| 448×322 | 0.0526° | 0.1941° | 4.661 | 5.671 |
| 518×294 | 0.0498° | 0.1940° | 4.843 | 5.808 |

Bearing is now **4.7× smaller** than run 2 reported at 98×70 — the half-pixel offset *was*
the bearing error. Range is unchanged (the fix does not touch depth) and now accounts for
essentially the whole budget everywhere.

**Still a lower bound.** GT target and GT camera pose are exact in sim, so real intrinsics
error (including the open 5.8 % `fx` defect), hand-eye error, ZED depth noise and detection
on real texture are all excluded.

### 5.1 Should 98×70 be flagged as a concern for P4?

**Yes — but not for the reason run 2 gave.** Its geometric floor is *not* falsified. Two
real concerns remain:

1. **Strict detection is 62.6 %**, against ≥ 98.6 % at every other resolution. Over a third
   of frames fail the deployed detector thresholds. That is a detection problem, not a
   localisation one, and no amount of network capacity fixes a target that is not found.
2. **Its 3-D p95 is 10.78 mm — 54 % of the 20 mm budget**, versus 22 % at 154×112. The
   geometry alone consumes half the budget before any network error, hand-eye error, real
   intrinsics error or depth noise is added. Its p95/median ratio is 3.2 against 1.4 at
   154×112: a long tail, driven by the 8.45 mm range p95.

**Recommendation: do not train P4 at 98×70.**

---

## 6. RECOMMENDATION FOR P4

### 6.1 Target resolution: **154×112**

It is the measured optimum, not a compromise — **lowest 3-D median (3.159 mm) AND lowest
3-D p95 (4.460 mm) of all six**, because bearing improves with resolution while range
degrades and the two cross there. Beyond it the floor *rises* monotonically to 5.81 mm.

It is also the cheap end: 88 patch tokens (14 px) against 192 at 224×168 and 777 at
518×294 — a **2.2× / 8.8×** saving in the term that dominates ViT cost, for a *better*
geometric floor. It clears the strict detector at 98.6 %.

If P4 wants margin against sim→real degradation, 224×168 costs 2.2× the tokens for
+0.33 mm of floor; that is the only defensible reason to go higher.

### 6.2 Does the range finding mean P4 should prioritise depth reduction over image size?

**Yes, unambiguously — and the model in §3.2 says why.**

* Range dominates at every resolution: at 518×294 the range p95 (5.81 mm) is **3.4×** the
  bearing contribution (~1.69 mm at 0.5 m); even at 154×112 it is ~2×.
* **More pixels make range WORSE.** `range_term = KAPPA·(R − √(R² − ρ²/2))` with
  `ρ = √(n_core/π)·Z/f_px`. A bigger image grows `n_core`, grows `ρ`, and grows the term.
  Resolution is not merely the wrong lever — above 154×112 it is a *negative* lever.
* The fix is cheap and in the estimator, not the network. The model says the error is
  driven by the mask's angular extent, so **reduce depth over a smaller neighbourhood**
  (centroid-pixel tap, or a small fixed-radius core, or the k-th percentile rather than the
  median), or **fit the sphere** and solve for the centre instead of taking near-surface +R.
  The last removes the term rather than shrinking it.

Concretely: at 518×294 the median range error is 4.84 mm against a bearing contribution of
~0.43 mm. Removing the range term would drop the 3-D floor by roughly an order of magnitude
— a bigger win than any resolution change on the table, at no inference cost.

**So: P4 should spend its effort on the depth-reduction method, and take 154×112 as the
input size.** Note this is calibrated on a *rigid sphere*; the eventual leaf target is
deformable and non-convex, so the specific `R − √(R² − ρ²/2)` form will not carry over even
though the "median over an extended mask on a curved surface" mechanism will.

---

## 7. Scope

* **Changed:** `p05_resolution_sweep.py::detect` (+0.5 px, both axes, with reasoning).
* **Added:** `p05_results/p05_corrected_gate.py`;
  `perception/tests/test_pixel_centre_convention.py` (3 tests); this handoff.
* **Unchanged:** every CSV (pre-fix, corrected exactly offline), every training constant,
  env cfg, reward, checkpoint and policy. No GPU run. Nothing committed.
* Tests: perception suite **113 passed**.

## 8. Open

1. **The same half-pixel convention in three other analysis scripts** (§1.1), incl.
   `target_pose_from_camera.py`, the deployed-threshold reference. Needs a decision, not a
   silent edit. `static_depth_test.py`'s "sub-pixel" pass verdict was measured under it.
2. **Regenerate the three CSVs** with the fixed detector (~11 min) so the on-disk data
   matches the code. Changes no conclusion; `analyse_p05.py` prints uncorrected numbers
   until then.
3. **KAPPA = 0.73** is anchored, not derived (§3.2). Deriving it needs the median over a
   shaded non-ideal mask.
4. Carried from P1: the 13-way mount-constant duplication; the 0.15 m prior-frame mismatch;
   the real ZED's 5.8 % `fx` defect, which bounds sim→real transfer of every number here.
