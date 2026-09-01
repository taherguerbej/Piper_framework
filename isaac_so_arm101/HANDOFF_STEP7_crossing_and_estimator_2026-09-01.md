# STEP 7 — the /14 constraint, and the true crossing point

**Scope kept.** Two blocking decisions resolved by reading, then **ONE** Isaac launch to
settle both open questions from `HANDOFF_STEP6_16x9_screening_2026-09-01.md` §3 in a
single run. No live camera config touched, no constant edited, no retraining, no P4
dataset generation, nothing committed. `--depth-reduce` stayed at its pinned
`full_mask_median` default for the whole run; the estimator fix was **read off the
per-method CSV columns, never applied**.

**Compute spent:** one 384-pose run, ~50 s of measurement. Step 6 spent two.

---

## 0. What this answers

Step 6 §3 shipped `176x99` as its single recommendation and flagged two things that could
overturn it. Both are now settled:

| Step 6 flag | verdict here |
|---|---|
| §3.2.1 `176x99` is not DINOv2-patch-divisible — "the patch grid and the geometry now disagree, and that is a decision, not a measurement" | **the constraint is dead weight.** Nothing in the baseline path enforces it. `176x99` is legal |
| §3.2.2 "the optimum may be below all three candidates" — `144x81` named as the natural probe | **measured.** `144x81` beats `176x99` but only ties the reference; the basin is flat, and the minimum was not bracketed from below |
| §3 caveat "if that fix lands, the ranking inverts to more-fx-is-strictly-better" | **confirmed, in the same run.** The ranking inverts completely and `224x126` wins on every axis |

---

## 1. THE /14 CONSTRAINT — **dead weight from the deferred path**

Exhaustive grep across code, tests and docs. Every site that mentions 14:

| site | kind | binds the baseline? |
|---|---|---|
| `training/dual_piper_vision_env_cfg.py:84` | **comment only** — no assert, no runtime check | no |
| `scripts/analysis/p05_resolution_sweep.py:259` | comment on the pinned `RESOLUTIONS` list | no |
| `perception/tests/test_p05_resolution_geometry.py:88` `test_all_resolutions_are_patch_divisible` | **the only executable enforcement anywhere** | iterates `RESOLUTIONS` only |
| `P4_ASPECT_RATIO_FINDINGS §2`, `STRATEGY_V2 §7.5/§8.1`, `CAMERA_STATUS_REVIEW` | prose, all citing DINOv2 | no |

`perception/labels.py` (`IMAGE_WIDTH/HEIGHT = 154/112`), `geometry.py`, `depth_reduce.py`,
the P3 contract and the P3 label generator contain **zero** patch arithmetic.

**The spec already retired it.** `STAGE0_MODULAR_SPEC_2026-08-24.md:231`: *"Must be
divisible by 14 **only if a ViT is ever adopted** (§4.3); the CNN baseline has no such
constraint."* §4.3 makes DINOv2 a fallback behind a named trigger (§4.7 metric 9,
OOD ÷ in-distribution > 2.0×) and rejects it on the merits — at any affordable resolution
the 5 cm target is a sub-pixel fraction of *one* 14-px patch, so a patch-token head has
nothing to localise. The `/14` candidate set came from `STRATEGY_V2 §8.1`, which §4.3
explicitly overrides.

**No tiling or patch-based augmentation dependency exists.** `STAGE0 §4.6` forbids *every*
geometric transform (flip/crop/rotate/resize/translate) because the head back-projects
through `K`; allowed augmentation is photometric + depth-corruption only. The "random
invalid patches ≤10% of pixels" are arbitrary rectangles on the depth channel — no grid.
The sim→real resize convention is scale-to-width-then-pad, a padding decision rather than
a divisibility one.

### The unexpected dependency, and it is /16 not /14

The baseline encoder (`STAGE0 §4.3`) is four stride-2 convs and the keypoint head
upsamples ×2 twice, so the logit map is `ceil(W/16)·4`, which equals `W/4` **only when the
edge is divisible by 16**. No candidate satisfies it in both axes, including the one in
force today:

| W×H | /14 | encoder map | head ×4 | true px-per-cell (W, H) |
|---|---|---|---|---|
| 154×112 *(current)* | yes | 10×7 | 40×28 | **3.850**, 4.000 |
| 176×99 | no | 11×7 | 44×28 | 4.000, **3.536** |
| 224×126 | yes | 14×8 | 56×32 | 4.000, **3.9375** |
| 144×81 | no | 9×6 | 36×24 | 4.000, **3.375** |

Benign **if and only if** the spatial-softmax→pixel mapping is derived from the actual map
shape. A hardcoded ×4 injects a systematic bearing bias — at 154×112 today it would be
**3.9% on u**. No student code exists yet (`tasks/reach/agents/rgbd_actor_critic.py` is the
v4a RL encoder, a different path with no resolution constraint), so this is a note to carry
into implementation, **not a live bug**.

### The one real coupling before adopting a non-/14 width

`test_labels.py:74` asserts `labels.IMAGE_WIDTH/HEIGHT == RESOLUTIONS[1]`. Adopting a
non-/14 width permanently means writing it into `RESOLUTIONS[1]`, which then **fails
`test_all_resolutions_are_patch_divisible`**. That test is the constraint's entire remaining
body; it must be deleted or rescoped to the P2 historical set as part of any adoption. That
is a **tripwire edit, not a design constraint** — but it will fire, and it should be done
deliberately rather than discovered.

---

## 2. THE ESTIMATOR FIX — ready, and it was already wired

The fix is `perception/depth_reduce.py`, method `core_median`:
`r_core = max(0.20 · r_mask, 1.0 px)`, median over that disk. The 39× (5.341 → 0.138 mm,
sphere at 518×294, Z = 0.50 m) is P2 cleanup §3.1, recorded in the module docstring
alongside the cube-45° 6×.

`p05_resolution_sweep.py` already carries `--depth-reduce {core_median, centre_pixel,
core_percentile, full_mask_median}`, same opt-in pattern as `--half-fov-deg`/`--resolutions`:

* default `full_mask_median` **is** P2's own hard-coded estimator — verified line by line
  (same `mask & isfinite & >0`, same erode-once-unless-empty, same median), so the pinned
  reproduction is untouched;
* **all four methods are written to every CSV row regardless of the flag** — the flag only
  picks which one feeds the headline `depth_meas_m` / `err_*` columns. One run therefore
  yields the ranking under all four estimators;
* it carries a runtime cross-check that `depth_reduce`'s negative control reproduces the
  sweep's own estimator, so the two implementations cannot drift silently.

**It had never been run.** The block is uncommitted working-tree code labelled "STEP 2",
and **Step 6's CSVs are 44 columns with no `z_<method>_m` among them** — they predate it.
The inversion question therefore could not be answered offline from Step 6's data; it
needed this run.

### The caveat that turned out to matter

The 39× does not transfer to screening resolutions. At 52.640° the 25 mm sphere is
4.90/2.94/1.96 px in radius at 0.30/0.50/0.75 m for 154×112, so `0.20·r_mask` lands under
1 px and **`MIN_CORE_RADIUS_PX = 1.0` binds in 7 of 9 candidate×distance cells**. Measured
`n_core` in the run confirms it: **3.2–4.3 pixels** against 20.6–62.5 for the full mask. §5
below is where that bites.

---

## 3. The run

| | |
|---|---|
| command | `p05_resolution_sweep.py --half-fov-deg 52.640 --resolutions 144x81,154x112,176x99,224x126 --poses-per-cell 32 --seed 20260820 --headless` |
| field | **52.640 deg** horizontal half-FOV = `atan((480/2)/183.23)`, the real ZED's derived effective field — identical to Step 6 run A |
| new point | **`144x81`**, exact 16:9 (`144/81 = 16/9`), fx **54.97** — sitting on the fx ≈ 54 crossing Step 6 §3.2 predicted lies below every candidate it screened |
| N | 32 poses per (distance × region) cell = **384**, 3 distances × 4 regions, seed 20260820 |
| estimator | headline `full_mask_median` (P2's); `core_median` read off the same rows |
| outputs | `p05_results/taskb_crossing_fov5264.csv`, `taskb_crossing.log`, `taskb_crossing_analyse.py`, `taskb_exit.txt` |

**Placement safety was settled offline, so the one launch could not be wasted on an abort.**
For identical-aspect cameras every term of the in-frame margin scales with `W`, so Step 6's
*global* worst margin of `+14.00 px` bounds `144x81` at `14.00 × 144/176 = +11.45 px`.
It ran without a waiver. Drift reproduced: `max |CAM_P_pose − CAM_P_plan| = 0.1803 mm`,
the same number as Step 6 and P2 run 2.

### The control, and it is exact

The three Step 6 resolutions were re-measured in this run beside the new one. Adding a
fourth camera to the shared `sim.render()` perturbed **nothing**:

| | max \|Δ\| over 3-D med/p95, bearing med/p95, range med/p95 vs Step 6 run A |
|---|---|
| 154x112 | **0.000000** |
| 176x99 | **0.000000** |
| 224x126 | **0.000000** |

`144x81` is therefore directly comparable to Step 6's published table, and the paired
deltas below are per-pose on the same frames.

---

## 4. Comparison table — 52.640 deg, N = 384 per resolution

### 4.1 Estimator as it stands (`full_mask_median` — what produced every published ranking)

| resolution | fx (px) | det% | **3-D med** | **3-D p95** | **bear med** | **bear p95** | **rng med** | **rng p95** | **pixel bias (du, dv)** | \|bias\| |
|---|---|---|---|---|---|---|---|---|---|---|
| **144x81** *(new)* | 54.97 | 100.0 | **3.159** | 4.417 | 0.1232 | 0.2499 | **2.735** | **4.203** | (−0.0011, +0.0050) | **0.0051** |
| 154x112 *(ref)* | 58.79 | 100.0 | 3.234 | **4.394** | 0.1096 | 0.2182 | 2.932 | 4.295 | (−0.0058, +0.0029) | 0.0065 |
| 176x99 | 67.18 | 100.0 | 3.508 | 4.612 | 0.0942 | 0.2157 | 3.315 | 4.520 | (+0.0095, +0.0081) | 0.0125 |
| 224x126 | 85.51 | 100.0 | 3.821 | 4.927 | **0.0764** | **0.2051** | 3.684 | 4.903 | (+0.0020, +0.0175) | 0.0176 |

### 4.2 Under the shrunk-neighbourhood fix (`core_median`, same rows)

| resolution | fx (px) | det% | **3-D med** | **3-D p95** | **bear med** | **bear p95** | **rng med** | **rng p95** | \|bias\| | mean n_core |
|---|---|---|---|---|---|---|---|---|---|---|
| 144x81 | 54.97 | 100.0 | 1.829 | 4.426 | 0.1232 | 0.2499 | 1.211 | 3.767 | 0.0051 | 3.2 |
| 154x112 | 58.79 | 100.0 | 1.626 | 3.470 | 0.1096 | 0.2182 | 1.095 | 2.734 | 0.0065 | 3.2 |
| 176x99 | 67.18 | 100.0 | 1.458 | 3.524 | 0.0942 | 0.2157 | 1.016 | 2.653 | 0.0125 | 3.5 |
| **224x126** | 85.51 | 100.0 | **1.256** | **2.413** | **0.0764** | **0.2051** | 0.783 | **2.044** | 0.0176 | 4.3 |

3-D and range in mm; bearing in degrees; pixel bias is the signed mean of
`(u_det − u_true, v_det − v_true)`.

**Bearing and pixel bias are byte-identical between the two tables**, as they must be — the
depth reduction never touches the centroid. That is the internal consistency check on the
recomputation, alongside `max |recomputed err_mm − CSV err_mm| = 0.0017 mm` under the
headline estimator, which is exactly the CSV's 1e-6 m depth rounding.

### 4.3 Paired per-pose 3-D deltas vs the `154x112` reference (mm, 95% CI, n = 384)

| pair | current estimator | under the fix |
|---|---|---|
| `144x81` − `154x112` | **−0.036 ± 0.109 — not significant** | **+0.257 ± 0.104** significant |
| `176x99` − `154x112` | +0.241 ± 0.097 significant | **−0.160 ± 0.097** significant |
| `224x126` − `154x112` | +0.599 ± 0.093 significant | **−0.460 ± 0.086** significant |

Every sign flips.

---

## 5. Does `144x81` locate a better crossing point than `176x99`?

**Yes against `176x99`. No against the reference. And the minimum is still not bracketed.**

Under the estimator as it stands, `144x81` beats `176x99` on every 3-D and range statistic
and posts the lowest 3-D median of all four. But against `154x112` the paired delta is
**−0.036 ± 0.109 mm — a tie**, and −2.3% on the median sits inside Step 6's own ±3.64%
screening band.

So Step 6 §3.2's prediction is confirmed **in direction** — the optimum is at or below the
reference, and every candidate Step 6 screened was on the range-dominated side — but what
is actually there is a **flat basin spanning fx 55–59, not a sharp crossing**. The only
thing this removes from contention is `176x99`.

**It did not bracket the minimum from below.** The 3-D median rises monotonically from
`144x81` upward; the curve never turned up. `144x81` is simultaneously the lowest point
measured and the lowest error. Locating a true minimum would need a point below fx 55,
which starts paying real bearing — already 0.1232° here against 0.0764° at `224x126`.

---

## 6. Does the estimator fix change which candidate wins? **Yes — it inverts everything.**

This is the larger result of the step. Under `core_median` the range term **stops rising
with fx and falls monotonically** — 1.211 → 1.095 → 1.016 → 0.783 mm — so **the crossing
does not exist**. It was an artifact of taking a median over an extended mask on a curved
surface, exactly as P2 §7 recorded. `224x126` then wins every statistic: best 3-D median
(1.256 mm, −22.7% vs the reference), best 3-D p95 (2.413 vs 3.470), best bearing, best range.

**The inversion is not specific to `core_median`.** All three shrunk-neighbourhood
reductions, recorded on the same rows, give the same ordering — the full-mask column is the
only one that ranks resolution backwards:

| resolution | full_mask_median | core_median | core_percentile | centre_pixel |
|---|---|---|---|---|
| 144x81 | 3.159 | 1.829 | 1.489 | 1.640 |
| 154x112 | 3.234 | 1.626 | 1.343 | 1.498 |
| 176x99 | 3.508 | 1.458 | 1.203 | 1.375 |
| 224x126 | **3.821** | **1.256** | **1.061** | **1.163** |

### The fix actively harms the small candidate

3-D p95 by standoff, current → fixed:

| | near 0.30 | nominal 0.50 | far 0.75 |
|---|---|---|---|
| **144x81** | 4.419 → 2.358 | 4.194 → 2.831 | 4.597 → **5.250** |
| 154x112 | 4.482 → 2.210 | 4.046 → 2.668 | 4.165 → 4.402 |
| 176x99 | 4.766 → 2.013 | 4.207 → 2.234 | 4.094 → 4.066 |
| 224x126 | 5.142 → 1.925 | 4.614 → 1.922 | 4.286 → 2.950 |

At 0.75 m the sphere is ~1.8 px in radius at `144x81`, the `MIN_CORE_RADIUS_PX = 1.0` floor
collapses the core to ~3 pixels, and the tail gets **worse than the un-fixed estimator**.
Going narrow and shrinking the neighbourhood are the same lever pulled twice, and pulling
both starves the estimator at the far standoff where bearing already binds hardest.

### Three caveats on the fix, stated plainly

1. **`CORE_RADIUS_FRAC = 0.20` is flagged PROVISIONAL in its own module** — measured against
   a noiseless renderer, re-derivation against real ZED depth noise deferred to contract O6.
   A 3-pixel median has essentially no noise rejection, which is precisely what real depth
   noise will attack. Every number in §4.2 is a sim-only lower bound in a stronger sense
   than §4.1's.
2. **`core_percentile` beats `core_median` at every resolution here** (1.061 vs 1.256 at
   `224x126`), consistent with the P3 finding that it wins on the real renderer. That is the
   O6 decision and was not settled by this step.
3. All of it inherits P0.5's self-consistency limit — GT target and GT camera pose exact,
   mount cancels — so these exclude real intrinsics error, hand-eye error and ZED depth noise.

---

## 7. What this means for the resolution decision

**The resolution should not be chosen under the current estimator.** Step 6 recommended
`176x99` and was explicit that the recommendation "should be re-read if the depth reduction
is changed first". It has now been read both ways in one run:

| | wins under `full_mask_median` | wins under any shrunk neighbourhood |
|---|---|---|
| candidate | `154x112` / `144x81` (tied) | **`224x126`** |

`224x126` — which Step 6 ranked **worst** — is also exact 16:9, /14-divisible, reproduces
the real ZED's frustum in both axes, and Step 6 already measured that its readback cost does
not separate from `154x112` at this scale. Its only cost is 1.64× the pixel budget.

Step 6's own suggestion that "ordering the estimator fix before the resolution decision
would be cheaper than measuring twice" is now **measured rather than argued**. The remaining
work is an estimator decision (O6: `core_median` vs `core_percentile`, and the pixel floor
against real depth noise), not a resolution sweep.

**Not done, deliberately:** no confirmation run, no full-fidelity validation, no live config
touched. The fx control at the pinned 55.000° for `144x81` was **not** run — it needs a
second launch, which this step forbade, and it does not bear on the ranking question.

---

## 8. Scope and provenance

* **Changed:** nothing. No source file was edited in this step.
* **Added:** `p05_results/taskb_crossing_fov5264.csv` (3072 rows, 55 columns),
  `taskb_crossing.log`, `taskb_crossing_analyse.py`, `taskb_exit.txt`, and this handoff.
* **Unchanged:** every camera config, `labels.py`, `dual_piper_vision_env_cfg.py`, every
  training constant, every checkpoint. No training run. No dataset generated. Nothing
  committed. `HALF_FOV_DEG` still reads `55.0` and `RESOLUTIONS[1]` still reads `(154, 112)`
  from source, so the tripwires that guard them are intact.
* **Tests:** `perception/tests` **150 passed** — run before the launch, including the AST
  test that cross-checks `depth_reduce.erode4` against the sweep's `_erode` by parsing the
  sweep source.

### Harness notes worth recording

**The `simulation_app.close()` hang reproduced, and it is not intermittent.** The run exited
`124` — killed by the `timeout -k 10 420` guard the launch was wrapped in. Measurement
finished in ~50 s; the remaining ~370 s were spent inside teardown, the same failure Step 6
logged at 9+ minutes. The data is complete and unaffected — the CSV, the drift figure and
the cell count are all printed before teardown, and §3's exactness check proves the three
shared resolutions are unchanged. **Wrap any P0.5 launch in a timeout and chain on the CSV
appearing, never on process exit.** After the kill, no Isaac or Kit process remained and
`nvidia-smi` reported no compute apps holding GPU memory.

**One assertion overstates its own tolerance.** The runtime cross-check printed
`max |depth_reduce.full_mask_median − the sweep's own estimator| = 0.000030 mm` where its
comment says "must be 0". That is float32-vs-float64 median averaging (`depth_reduce` casts
to float64 first) — 30 nanometres, not drift. The text will read as a failure to the next
person and should be given a stated tolerance.

**Step 6's CSVs cannot be re-ranked offline.** They are 44 columns and predate the
per-method `z_<method>_m` block. Anything that wants a retrospective estimator comparison
needs a re-run, or must use this step's CSV.
