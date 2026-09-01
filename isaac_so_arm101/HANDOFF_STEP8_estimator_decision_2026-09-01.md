# STEP 8 — the depth-reduction decision, and the final resolution recommendation

**Recommendation: `224x126` + `core_median`. Awaiting approval.**

**Scope kept.** Analysis only. **No GPU, no Isaac launch, no new data.** Everything below
is read out of `p05_results/taskb_crossing_fov5264.csv`, the single CSV Step 7 collected
(3072 rows, 4 resolutions x 384 poses, 52.640 deg field, seed 20260820). No live config
touched, no constant edited, no test changed, nothing committed.

**This closes the question Step 7 opened and left open**: Step 7 proved that any shrunk
neighbourhood inverts the resolution ranking, but compared the shrunk methods only against
the old full-mask baseline, never against each other. That comparison is the whole of §1.

---

## 0. Why this comparison is unusually clean

All four reductions are computed on the **same mask** and the **same centroid**, on the
same row, in the same pass. So:

* the **bearing term and the pixel bias are byte-identical** across the four methods;
* **every difference reported here is the range term alone**;
* method comparisons are **exactly paired** — no pose matching, no resampling, no
  screening-noise band needed for a method-vs-method claim.

This is a stronger comparison than any resolution comparison in P2, Step 6 or Step 7, all
of which had to pair across separately rendered cameras.

**One thing it is not:** a validation. It inherits P0.5's self-consistency limit — GT target
and GT camera pose exact in sim, the mount cancels, the renderer is noiseless — so every
number is a **lower bound**. §4 is the part that matters most.

---

## 1. Head-to-head — the three shrunk methods against each other

3-D error in mm. **Bold = best of the three shrunk methods in that cell.**

| res | method | **near 0.30** med / p95 | **nominal 0.50** med / p95 | **far 0.75** med / p95 | pooled med / p95 | range **bias** | range **IQR** |
|---|---|---|---|---|---|---|---|
| **144x81** | core_median | 1.180 / 2.358 | 1.743 / 2.831 | 2.832 / 5.250 | 1.829 / 4.426 | +1.205 | **1.212** |
| | core_percentile | **1.106** / **2.116** | **1.435** / **2.700** | **2.347** / **3.943** | **1.489** / **3.412** | **−0.003** | 1.499 |
| | centre_pixel | 1.142 / 2.626 | 1.596 / 3.106 | 2.455 / 5.506 | 1.640 / 4.019 | +0.652 | 1.284 |
| **154x112** | core_median | 1.180 / **2.210** | 1.579 / **2.668** | 2.455 / 4.402 | 1.626 / 3.470 | +1.095 | **0.961** |
| | core_percentile | **1.029** / 2.363 | **1.243** / 2.733 | **1.800** / 4.322 | **1.343** / **3.181** | **−0.006** | 1.314 |
| | centre_pixel | 1.151 / 2.336 | 1.487 / 2.800 | 2.118 / **4.198** | 1.498 / 3.563 | +0.617 | 1.349 |
| **176x99** | core_median | 1.238 / **2.013** | 1.309 / **2.234** | 2.199 / 4.066 | 1.458 / 3.524 | +1.012 | **0.865** |
| | core_percentile | **0.942** / 2.141 | **1.076** / 2.258 | **1.841** / **3.844** | **1.203** / **2.900** | **−0.068** | 1.334 |
| | centre_pixel | 1.038 / 2.165 | 1.199 / 2.905 | 2.092 / 4.073 | 1.375 / 3.443 | +0.583 | 1.019 |
| **224x126** | core_median | 1.145 / **1.925** | 1.083 / 1.922 | 1.606 / 2.950 | 1.256 / 2.413 | +0.783 | **0.516** |
| | core_percentile | **0.975** / 2.193 | **0.951** / **1.825** | **1.276** / **2.833** | **1.061** / **2.289** | **−0.093** | 1.270 |
| | centre_pixel | 1.119 / 2.081 | 0.955 / 2.187 | 1.509 / 3.169 | 1.163 / 2.725 | +0.542 | 0.796 |

The full-mask baseline, for reference, is pooled 3.159 / 3.234 / 3.508 / 3.821 mm median
across the four resolutions — every shrunk method beats it everywhere except at the far
standoff, which is §2.

### Paired per-row deltas, `core_percentile − core_median` (mm, 95% CI, `*` = significant)

| res | pooled | near | nominal | far |
|---|---|---|---|---|
| 144x81 | −0.388 ± 0.096 * | −0.142 ± 0.059 * | −0.278 ± 0.135 * | −0.744 ± 0.237 * |
| 154x112 | −0.273 ± 0.094 * | −0.125 ± 0.071 * | −0.232 ± 0.136 * | −0.463 ± 0.235 * |
| 176x99 | −0.245 ± 0.085 * | −0.170 ± 0.058 * | −0.202 ± 0.118 * | −0.362 ± 0.219 * |
| 224x126 | −0.158 ± 0.058 * | −0.044 ± 0.065 | −0.168 ± 0.089 * | −0.263 ± 0.134 * |

### Verdicts

* **`centre_pixel` is out.** `core_percentile` beats it in **12 of 12** cells (+0.023 to
  +0.391 mm, significant in 11). It also holds `n = 1` by construction — zero noise
  rejection — which §3 makes decisive.
* **`core_percentile` wins this dataset outright**: best median in **12/12** cells, best p95
  in **8/12**, by 0.16–0.39 mm pooled, significant at every resolution.
* **It is nonetheless not the recommendation.** §3 gives the three reasons, all measured
  from these same rows.

---

## 2. Far standoff (0.75 m) — and the premise Step 7 left implicit is wrong

| res | full-mask p95 | core_med p95 | core_pct p95 | centre p95 | fix vs doing nothing |
|---|---|---|---|---|---|
| 144x81 | 4.597 | **5.250** | 3.943 | **5.506** | `core_median` and `centre_pixel` **HURT** |
| 154x112 | 4.165 | **4.402** | **4.322** | **4.198** | **all three HURT** |
| 176x99 | 4.094 | 4.066 | 3.844 | 4.073 | break-even |
| **224x126** | 4.286 | **2.950** | 2.833 | 3.169 | **helps by 1.34 mm** |

**Which method degrades least at range: `core_percentile`.** It is the only one that never
loses to the full mask at any resolution. Among the robust methods, `core_median` degrades
least — and it is fine at 224x126 while being catastrophic at 144x81.

### Does `224x126` avoid the problem by keeping more pixels? **No — it keeps the fewest.**

`MIN_CORE_RADIUS_PX = 1.0` binds at every resolution and standoff in this study, so the core
is a ~3-pixel disk regardless of how many pixels the camera has. Core sample size at far:

| res | core_median n_px | core_percentile n_px | centre_pixel n_px |
|---|---|---|---|
| 144x81 | 3.27 | 3.27 | 1.00 |
| 154x112 | 3.15 | 3.15 | 1.00 |
| 176x99 | 3.16 | 3.16 | 1.00 |
| **224x126** | **2.88** | **2.88** | 1.00 |

`224x126` avoids the far-standoff failure for two different reasons, and neither is sample
size:

**(a) It is the only resolution where the core is actually a reduction.** Eroded full-mask
size at far against the core it is replaced by:

| res | full-mask n_px | core n_px | reduction |
|---|---|---|---|
| 144x81 | 2.69 | 3.27 | **0.82× — the "shrunk" core is BIGGER** |
| 154x112 | 3.84 | 3.15 | 1.22× |
| 176x99 | 6.09 | 3.16 | 1.93× |
| 224x126 | 13.12 | 2.88 | **4.55×** |

**This is the mechanism behind Step 7's flag.** At 144x81/far the eroded mask is already
~3 px, so the 1-px disk shrinks nothing — it selects a *different, slightly larger* set that
re-admits silhouette-ring pixels the erosion had deliberately removed as flying pixels. The
"fix" is a lateral move onto worse data. At 154x112 it is barely a reduction (1.22×) and
loses for the same reason.

**(b) Its core spans less of the sphere.** The 1-px core's footprint on the target is
`r_core · Z / fx`:

| res | core footprint at far | as % of the 25 mm sphere radius |
|---|---|---|
| 144x81 | 13.64 mm | 54.6% |
| 154x112 | 12.76 mm | 51.0% |
| 176x99 | 11.16 mm | 44.7% |
| **224x126** | **8.77 mm** | **35.1%** |

Less curvature inside the sample, hence less bias — at the same pixel count.

---

## 3. The decision

### 3.1 Resolution — `224x126`, and there is no tail to trade against the median

Under `core_median` it wins the median **and every tail statistic** at **every** standoff:

| standoff | 224x126 med / p95 / p99 / max | best of the other three |
|---|---|---|
| near 0.30 | **1.145 / 1.925 / 2.367 / 2.389** | 1.180 / 2.013 / 2.427 / 2.522 |
| nominal 0.50 | **1.083 / 1.922 / 2.231 / 2.527** | 1.309 / 2.234 / 2.842 / 3.001 |
| far 0.75 | **1.606 / 2.950 / 3.296 / 3.425** | 2.199 / 4.066 / 4.568 / 4.959 |

The far-range-robustness-versus-near-accuracy trade this step was asked to weigh **does not
exist for this candidate**: `224x126` is dominant on both, and it is the only candidate
whose far tail *improves* rather than degrades under the fix. It also has the tightest range
IQR of any resolution/method pair in the study (0.516 mm).

Cost: 1.64× the pixel budget (28 224 vs 17 248). Step 6 measured readback as not separable
at this scale (1.71 vs 2.13 ms — the smaller camera was *slower*), so this is not a
throughput decision. It is additionally exact 16:9, matches the real ZED frustum in both
axes, and is /14-divisible — the last being free rather than required (Step 7 §1).

### 3.2 Estimator — `core_median`, despite `core_percentile` winning the sim data

Three findings, all measured from these same rows, say the `core_percentile` win will not
survive contact with a real sensor.

**1. `core_percentile` is not a percentile here — it is the minimum.** With `n_core ≈ 3`,
`np.percentile(x, 10)` interpolates 20% from the smallest toward the second-smallest:

| n_core | index into the sorted core | what it is |
|---|---|---|
| 3 | 0.20 of 2 | the minimum, 20% toward the 2nd-smallest |
| 4 | 0.30 of 3 | the minimum, 30% toward the 2nd-smallest |
| 5 | 0.40 of 4 | the minimum, 40% toward the 2nd-smallest |

It is `min`-of-3 at **every** resolution and standoff in this study. Under real depth noise,
min-of-N is the least robust statistic available: it latches onto every negative excursion
and every flying pixel, and its bias grows with the noise it is meant to reject.

**2. Its near-zero bias is sphere-specific cancellation, and the sphere is provably the
whole story.** `core_median`'s residual bias tracks the predicted sagitta over the core
footprint (`a²/4R`) across all 12 (resolution × standoff) cells:

> **Pearson r = 0.9835, least-squares slope 0.893 (measured / predicted).**

The residual is essentially 100% curvature. So on a **planar** face — `depth_reduce.py`'s
own `KAPPA = 0.00` case, which is the ArUco target the deployed estimator actually detects —
`core_median`'s bias goes to **zero**, while `core_percentile`'s cancellation has nothing
left to cancel and becomes a noise-driven near bias of comparable size and opposite sign.
This is precisely the shape-dependence the module docstring was written to avoid, and it is
why `core_median` was adopted as the default in the first place. `core_percentile` also pays
**2.5× the spread** for its bias win (IQR 1.270 vs 0.516 at 224x126): it wins on the
shape-dependent term while losing on the shape-independent one.

**3. `core_median` at n = 3 does exactly what its floor was sized for.** Median-of-3 rejects
one bad tap; `centre_pixel` (n = 1, always) rejects none; min-of-3 anti-rejects.
`MIN_CORE_RADIUS_PX = 1.0` is documented as "the smallest core that can reject a single bad
tap at all", and that is what it delivers.

**The premium for this choice is 0.158 ± 0.058 mm at 224x126** — 0.8% of the 20 mm/axis
budget — paid against a failure mode the renderer structurally cannot exhibit.

**`core_percentile` is deferred, not rejected.** It is the named challenger for O6, and if
real noise turns out to be small it should be adopted and this decision reversed.

---

## 4. This is a sim-only lower bound. What O6 must establish.

Every number above comes from a **noiseless renderer** with **exact GT target and GT camera
pose**, where the mount cancels. It excludes real intrinsics error, hand-eye error and all
ZED depth noise. `CORE_RADIUS_FRAC = 0.20` is flagged PROVISIONAL in its own module for
exactly this reason. Both halves of the recommendation are conditional on the following,
stated as pre-registered predictions so they can fail:

| # | what O6 must measure | pre-registered prediction | what a failure would change |
|---|---|---|---|
| 1 | All four reductions re-run on **real ZED frames** at 0.30 / 0.50 / 0.75 m | `core_percentile`'s advantage shrinks toward zero and **inverts** — min-of-3 absorbs noise it cannot reject | if it **holds** at real noise levels, adopt `core_percentile` and reverse §3.2 |
| 2 | Both methods on a **planar** target (the cheap decisive test) | `core_median` bias → ≈ 0; `core_percentile` bias → negative. Follows directly from r = 0.98 | if `core_median` keeps a bias on a plane, the sagitta account is wrong and §3.2's reasoning collapses |
| 3 | **Spatial correlation length** of ZED depth noise | stereo depth is block-matched, so adjacent pixels are **not** independent | if noise is correlated over ~5 px, a 3-px core carries **one** independent sample and median-of-3 rejects nothing → `MIN_CORE_RADIUS_PX` must rise, which reintroduces the sagitta bias and can change the **resolution** answer too |
| 4 | **Valid-depth fraction at 0.75 m** on the real target | `224x126`'s far margin rests on the full mask still holding 13.1 px at far | real depth drops invalid returns near the silhouette; if the usable mask falls below ~5 px, `224x126` collapses into the same regime that makes `144x81` fail today (§2a) |
| 5 | Re-derivation of **`CORE_RADIUS_FRAC = 0.20`** against measured noise | — | it was chosen against a noiseless renderer at 518x294; the floor binds at every resolution here, so the fraction is currently inert and untested |

**Also still open, unchanged and not addressable by any sim resolution study:** the measured
**5.8% `fx` defect** (183.23 vs implied 193.8; PnP 0.695 m vs depth/tape 0.735 m). A per-ray
scale error is not absorbable into a rigid mount, and it prices nothing in sim.

---

## 5. Where this leaves the resolution question

| step | recommended | under which estimator |
|---|---|---|
| Step 6 | `176x99` | `full_mask_median` (P2's), explicitly flagged as provisional |
| Step 7 | inversion demonstrated; no single pick | both, side by side |
| **Step 8** | **`224x126`** | **`core_median`** |

`176x99` does not win under any estimator in this study. It was Step 6's answer because
under the full mask the range term rose with `fx`, and that rise was an estimator artifact.
Under every shrunk neighbourhood the ordering is monotone in `fx` and `224x126` is the
largest candidate measured — which means **the true optimum may be above it**, and nothing
here brackets it from above. That is a live question, but it is a *cheap* one: the trend is
smooth, and the next probe (`308x168` or similar) can be added to any future sweep at the
cost of one more camera in the same launch.

---

## 6. Scope and provenance

* **Changed:** nothing. No source file, no config, no test, no constant.
* **Added:** `p05_results/o6_estimator_decision.py` — the whole analysis, re-runnable on CPU
  in seconds with `env -u PYTHONPATH .venv/bin/python p05_results/o6_estimator_decision.py`.
  And this handoff.
* **Unchanged:** `labels.py` still reads `154x112`; `dual_piper_vision_env_cfg.py` still
  reads `154x112`; `depth_reduce.py`'s default is still `core_median` and its constants are
  untouched; `HALF_FOV_DEG` still reads `55.0`. **The recommendation is written down, not
  applied.**
* **Data:** `p05_results/taskb_crossing_fov5264.csv` only. No new run, no GPU time.
* **Tests:** not re-run — nothing was changed that could affect them (150 passed as of
  Step 7).

### Note for whoever applies this

Adopting `224x126` means writing it into `labels.IMAGE_WIDTH/HEIGHT`,
`dual_piper_vision_env_cfg.CAMERA_WIDTH/HEIGHT` and `RESOLUTIONS[1]` together —
`test_labels.py::test_resolution_is_the_p2_optimum` pins all three to one value and will
fire if they drift apart. `224x126` **is** /14-divisible, so unlike `176x99` it does **not**
also require touching `test_all_resolutions_are_patch_divisible` (Step 7 §1). And per
`dual_piper_vision_env_cfg.py:84`'s own warning, `focal_length` must stay **solved** from the
half-FOV — it must never be hand-set to compensate for a resolution change.
