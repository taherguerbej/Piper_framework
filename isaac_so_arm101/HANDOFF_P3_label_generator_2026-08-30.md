# P3 — the label generator is built, verified, and cross-validates against P2. Steps 1–5 done.

**Task type:** design + small-scale build. No network, no training, no full dataset, no GPU.
**Result: all six pre-registered gates PASS on a 500-frame smoke set**, and — the number that
matters most — **the new generator independently reproduces P2's Isaac-measured geometry floor
to within 6 % on bearing and 15 % on range** when run with P2's own estimator. Two independent
paths to the same geometry agree.

Nothing committed. Nothing in `v5-R`, `v5-S`, any checkpoint or any env cfg was touched.

---

## 0. Where to look

| what | where |
|---|---|
| the label spec + the pre-registration (written BEFORE the run) | `P3_LABEL_SPEC_AND_PREREG_2026-08-30.md` |
| the labeller / P0.6 frustum + regime | `src/isaac_so_arm101/perception/labels.py` **(new)** |
| the depth-reduction interface | `src/isaac_so_arm101/perception/depth_reduce.py` **(new)** |
| the non-learned baseline (recovery half of the round trip) | `src/isaac_so_arm101/perception/baseline_estimate.py` **(new)** |
| the analytic sphere renderer | `perception/synthetic.py` **(extended)** |
| `project()` / `intrinsics_from_half_fov()` | `perception/geometry.py` **(extended)** |
| tests | `perception/tests/test_labels.py`, `test_depth_reduce.py` **(new)**, `test_pixel_centre_convention.py` **(extended 6 → 9)** |
| the P0.6 tripwire, now an extension rather than an absence check | `contract/tests/test_stage0_contract.py` **(edited)** |
| the generator | `scripts/vision/p3_generate_smoke_dataset.py` **(new)** |
| the smoke set | `p3_results/smoke/` — `smoke.npz`, `manifest.csv`, `report.json`, `overlays/` |

`env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101 -q --ignore=src/isaac_so_arm101/perception/live_detect_test.py`
→ **351 passed, 11.2 s** (perception alone: 150, was 113).
Regenerate: `env -u PYTHONPATH .venv/bin/python scripts/vision/p3_generate_smoke_dataset.py --frames 500 --out p3_results/smoke` (~90 s, CPU).

---

## 1. STEP 1 — the label specification (quoted)

Full text in `P3_LABEL_SPEC_AND_PREREG_2026-08-30.md`. The five points, quoted:

> **1. Quantity.** The target's **CENTRE position, as a 3-vector. Position only. Orientation is
> DEFERRED.** Justified from the consuming code: `v5-S` reads a unit bearing plus a normalised
> range (`dual_piper_v5s_obs.py:145,160`); `v5-R` reads a position plus staleness and
> confidence (`dual_piper_v5r_obs.py:99,116,137`); the wire contract carries
> `point_cam(3)·confidence(1)·valid(1)·route·disagreement_m·quality` (`STAGE0 §7.1`).
> **No consumer reads a target orientation, so none is invented.**
>
> **2. Frame.** The **ROS optical frame**, origin at the left lens, `+X` right, `+Y` down,
> `+Z` forward — `geometry.py`'s documented convention, unchanged. Chosen over base frame
> deliberately: a base-frame label composes through `T_link6_optical` and bakes the current
> nominal mount into the weights. In this repository that is not hypothetical — the mount
> constant exists in **13 copies with one pair under test** (P1 §3.1), the copy the sweep
> actually uses is *not* the tested one, the real hand-eye solve **has never been run**, and a
> 90° error in that same chain survived for months. In the optical frame the mount enters only
> at the four-line downstream conversion (`adapter_estimate_to_rightbase`), which is
> independently correctable.
>
> **3. Units.** **Metres, unnormalised.** Fixed analytic scaling, never dataset statistics.
> At 154×112: `fx = fy = 53.9160 px`, `cx, cy = 77.0, 56.0`, horizontal half-FOV 55.0°,
> **vertical half-FOV 46.09° (derived)**. Pixel `i` spans `[i, i+1)`, centre at **`i + 0.5`**.
>
> **4. Not visible.** **Not a position and not zero** — zero is a valid in-frame position (it
> is the lens itself). Absence is carried by `regime = HIDDEN` and `position_weight = 0.0`
> **exactly**, and the loss-facing accessor `labels.regression_target()` returns **NaN** for
> the position of every zero-weight row, so a forgotten mask fails loudly on the first batch
> instead of quietly training the network to invent a position for an absent target.
>
> **5. Depth.** The stored label's range **does not come from the depth image at all** — it is
> simulator ground truth composed forward through the render-time pose. The depth image is
> reduced only on the RECOVERY side, by **median over the depth-valid mask pixels within
> `r_core = max(0.20 × r_mask, 1.0 px)` of the centroid**. No `KAPPA`, no sagitta correction.

**Verified against P1's inventory rather than assumed** — the consumer table above is quoted
from `HANDOFF_P1_perception_inventory_2026-08-30.md` §2.1–2.2, not from the Stage-0 spec.

### 1.1 The number the brief asked for, and it is not `0.20×`

`0.20 × r_mask` **degenerates at the adopted resolution and P2 could not have seen it.** P2
measured `0.20×` at 518×294, where the 25 mm sphere at 0.50 m is ~9 px in radius. At 154×112
the same sphere is `fx·r/Z = 53.916 × 0.025 / 0.5` = **2.70 px**, so `0.20 × r_mask = 0.54 px`
— below one pixel — and the rule taken literally collapses to the single centre pixel, which
is P2's *ablation* B, not its baseline A, with no noise rejection at all.

So the value in force is **`r_core = max(0.20 × r_mask, 1.0 px)`, `MIN_CORE_RADIUS_PX = 1.0`**,
which keeps the 4-neighbourhood (a radius-1.0 disk holds 5 grid pixels; ~3 survive the mask at
this scale). Pinned by `test_depth_reduce.py::test_the_020_fraction_alone_collapses_to_one_pixel_at_154x112`.
It is not just a safety floor — it **measurably wins** at 500 frames (§4.3).

---

## 2. STEP 2 — the round trip. Numbers, not pass/fail

Forward: `target_pos_w --T_world_optical⁻¹--> point_cam* --project(K)--> (u*,v*)`.
Backward: render → red-blob detect (`+0.5`) → `reduce_depth` → `backproject` → `+ r` along the
ray. **The two must agree**; the tolerance was fixed in writing before the run.

`test_labels.py::test_round_trip_meets_the_preregistered_gates`, N = 300 CLEAR:

| quantity | measured | pre-registered bar | P2's measured floor @154×112 |
|---|---|---|---|
| **3-D median** | **1.603 mm** | ≤ 4.739 (1.5 × P2) | 3.159 mm |
| **3-D p95** | **3.640 mm** | ≤ 6.690 (1.5 × P2) | 4.460 mm |
| 3-D max | 6.408 mm | — | — |
| bearing median | 0.1281° | — | 0.1214° |
| bearing p95 | **0.2390°** | ≤ 0.3721 | 0.2481° |
| range median | 0.604 mm | — | 2.760 mm |
| range p95 | **3.190 mm** | ≤ 6.444 | 4.296 mm |
| mean signed `du` | **+0.0056 px** | \|·\| ≤ 0.15 | +0.0093 px |
| mean signed `dv` | **−0.0031 px** | \|·\| ≤ 0.15 | +0.0080 px |

**All six gates PASS.** Early-abort bar (contract §10, median > 9.5 mm): 1.603 mm, PASS.

**The directional prediction held, and that is the part that matters.** The spec recorded, in
advance, that an analytic renderer *should* come in better than P2's Isaac numbers rather than
merely inside 1.5× — and that landing near the gate would mean the chain was broken even
though the gate passed. It came in **2.0× better on 3-D median** and **4.6× better on range
median**, with bearing essentially identical. Nothing needed diagnosing.

### 2.1 The cross-validation — contract implementation-order step 8, done at 500 frames

Contract §15: *"Step 8 is the one that matters. The P2 sweep and this generator are two
independent paths to the same geometry; if they disagree, one of them is wrong."*

Run the generator's frames through **P2's own estimator** (`full_mask_median`, the negative
control) instead of the new small core, and the two paths are directly comparable:

| quantity | P2, Isaac renderer | P3, analytic renderer, **same estimator** | ratio |
|---|---|---|---|
| range median | 2.760 mm | **2.336 mm** | 0.85 |
| bearing median | 0.1214° | 0.1281° | 1.06 |
| bearing p95 | 0.2481° | 0.2390° | 0.96 |
| mean pixel bias | +0.0093 / +0.0080 px | +0.0056 / −0.0031 px | both ≈ 0 |

**Two independently written pipelines, two different renderers, agreeing to 6 % on bearing and
15 % on range.** Bearing is the tighter agreement and the more meaningful one: it is set by
pixel quantisation of a ~5 px blob and by the projection convention, which is exactly what a
frame or half-pixel defect would corrupt. The residual 15 % on range is where a difference is
*expected* — Isaac's shaded, anti-aliased silhouette produces a slightly different colour mask
than an analytic hard edge, and the reduction reads depth over that mask.

### 2.2 The mutations, asserted rather than described

| defect | injected as | effect | test |
|---|---|---|---|
| `r_offset` dropped | `radius_m = 0.0` | error > 20 mm (the whole budget) | `test_dropping_the_radius_correction_breaks_the_round_trip` |
| half-pixel reverted | index-mean centroid | `du` moves by 0.5 px, gate bar is 0.15 | `test_reverting_the_half_pixel_convention_breaks_the_gate` |
| mask made decorative | loss ignores `position_weight` | loss changes materially; NaN via the accessor | `test_ignoring_the_weight_changes_the_loss_materially` |
| labeller becomes the cone | `in_frustum` = 55° circle | fails at 50° vertical | `test_stage0_contract.py` invariant 4 |

---

## 3. STEP 3 — visibility and occlusion

**Visibility is `visible_fraction`, computed as mask coverage** (contract §5.2 method (a)):
in-image pixels where the target is the *nearest* surface, ÷ the count the same pose gives with
occluders removed **and the image boundary ignored**. The extended denominator is what makes
edge-of-frame clipping fall out of the same quantity as occlusion — no separate clipping rule.

**Two visibility definitions now exist deliberately, and the standing rule is satisfied by
making them disagree on purpose rather than by merging them.** `v5-S`'s circular 55° cone
(`dual_piper_v5s_obs.py:71`) stays exactly where it is as the reward and gate definition; the
labeller uses the rectangular frustum from the actual intrinsics. `STRATEGY_V2 §P0.6`'s exit
criterion is that they **must** disagree where geometry says so, and it is now an assertion:

| case | cone | frustum | why |
|---|---|---|---|
| 50° off-axis **vertically** | visible | **not** visible | image is 46.09° vertical, cone is 55° |
| image **corner** | **not** visible | visible | rectangle reaches past the circle |
| dead centre | visible | visible | the sanity half |

Boundary cases, all in `test_labels.py`:

| case | result |
|---|---|
| fully visible | `vf = 1.000`, CLEAR, weight 1.0 |
| occluder sliding across (Δx = 0.00 → 0.05 m) | `vf` rises **monotonically** 0.000 → intermediate; at least one lands strictly inside (τ_lo, τ_hi) |
| fully occluded | `in_frustum = True` (geometry) **and** HIDDEN (occlusion), weight **0.0** |
| out of frame | `vf = 0.000`, `in_frustum = False`, HIDDEN — same mechanism, no special case |
| half outside the left edge | `vf ≈ 0.5` with no clipping rule |
| behind the pupil | `uv = NaN`, not the mirrored in-image point |
| visible in RGB, **no depth return** | `vf` **unchanged at 1.0** (never reads depth) and the estimator returns `None` — the case stays visible and separable, as contract §5.2 requires |
| just inside / outside each of the 4 edges | `in_frustum` flips at the boundary |
| at / behind `z_near` | rejected |

**The mask is load-bearing, demonstrated by breaking it.** `regression_target()` returns NaN
for zero-weight rows; a naive unmasked MSE over the same set gives a materially different,
larger number, and a naive mean over the accessor's own output is NaN. Both asserted.

---

## 4. STEP 4 — the smoke dataset

**500 frames, 50 episodes × 10, 154×112, CPU, ~90 s.** `p3_results/smoke/`.
Byte-reproducible: two runs at the same seed give a **byte-identical `manifest.csv`** and
identical arrays (contract test 12; `np.array_equal` reports a difference only because
NaN ≠ NaN in the `depth` and `uv_star` arrays, which is the intended sentinel).
**Split integrity (contract test 11): 50 episodes, none spanning two splits**, 400/50/50.

### 4.1 Achieved distribution

| regime | n | share | target | range med | range span | bearing med | bearing p95 | `vf` med | weight med |
|---|---|---|---|---|---|---|---|---|---|
| CLEAR | 300 | **0.600** | 0.60 | 0.547 m | 0.29–1.20 | 28.00° | 49.11° | 1.000 | 1.000 |
| PARTIAL | 75 | **0.150** | 0.15 | 0.581 m | 0.30–1.18 | 29.22° | 48.55° | 0.557 | 0.557 |
| HIDDEN | 125 | **0.250** | 0.25 | 0.763 m | 0.30–2.44 | 54.56° | 168.71° | 0.000 | **0.000** |

Mix reasoning, from `v5-S`'s own evaluation rather than an arbitrary split: the adopted
`model_399` holds `in_view_frac` at **0.7786 static / 0.8081 moving** against the *circular*
cone (`HANDOFF_stage3h`); the rectangular frustum is tighter, so ~0.75 in-frustum is the
realistic figure and the remaining quarter is hidden. A searcher with a working decoupling gate
keeps the target visible **most, not all** of the time, and P4 cannot learn the visibility
signal from an always-visible set.

**Coverage.** CLEAR bearing spans **1.18° → 50.72°** (min / p25 9.93 / med 28.00 / p75 37.46 /
max) — the full frustum out to the corners, not a cluster at the centre. Range spans 0.292 →
2.441 m overall, median 0.578 m, p95 1.205 m. HIDDEN is split **66 out-of-frustum / 59
occluded**, so both mechanisms are exercised rather than one standing in for the other; 24 of
the out-of-frustum frames are *behind the pupil* and carry `uv = NaN`. PARTIAL `visible_fraction`
spans exactly [0.100, 0.900] = [τ_lo, τ_hi] by construction, median 0.557.

### 4.2 Round trip on the generated set

Identical to §2 (that table **is** the generated set): 3-D median **1.603 mm**, p95
**3.640 mm**, all gates PASS. Error grows with range as geometry says it must:

| range band | n | 3-D med | 3-D p95 | \|range\| med | bearing span |
|---|---|---|---|---|---|
| 0.25–0.40 m | 75 | 0.978 mm | 1.623 mm | 0.171 mm | 1.2–37.7° |
| 0.40–0.62 m | 107 | 1.545 mm | 2.233 mm | 0.629 mm | 2.3–50.7° |
| 0.62–0.95 m | 102 | 2.441 mm | 4.156 mm | 1.242 mm | 2.0–50.6° |
| > 0.95 m | 16 | 2.950 mm | 5.239 mm | 1.393 mm | 45.6–50.3° |

Detection: **300/300 CLEAR, 75/75 PARTIAL, 0/125 HIDDEN.** See §6 for why that last number is
weaker evidence than it looks.

### 4.3 Depth reduction, measured on these frames — the `1.0 px` floor earns its place

Same 300 frames, method swapped (contract §6.2's ablation list):

| strategy | status | 3-D med | 3-D p95 | \|range\| med | med n px |
|---|---|---|---|---|---|
| **`core_median`** (0.20×, floor 1.0 px) | **A — baseline** | **1.603** | **3.640** | **0.604** | 3 |
| `centre_pixel` | B — ablation | 1.689 | 4.665 | 0.739 | 1 |
| `core_percentile` (10th) | B — ablation | 1.748 | 3.873 | 0.886 | 3 |
| `full_mask_median` | B — negative control (= P2) | 2.839 | 3.947 | 2.336 | 12 |

Three things worth reading off this:

1. **The floor is not merely defensive.** `core_median` beats the degenerate `centre_pixel` by
   **28 % on p95** (3.640 vs 4.665) on a *noiseless* renderer, where noise rejection should buy
   nothing. Three pixels beat one because the centroid does not land on the true centre, and a
   single tap inherits the whole centroid error; a small median does not.
2. **Shrinking the neighbourhood is worth 3.9× on range** (2.336 → 0.604 mm median) at the
   adopted resolution, reproducing P2 cleanup §3.1's mechanism on rendered frames rather than
   in a numerical simulation.
3. **The 10th percentile is worse than the median**, which was the plausible-sounding
   alternative (the near surface is the minimum of the distribution). It is not adopted.

### 4.4 Visual check

12 overlays in `p3_results/smoke/overlays/` (`overlay_index.json` carries each frame's
`point_cam`, `uv_star`, `visible_fraction`, `position_weight`). White cross = projected label,
black cross = recovered centroid. **Inspected: the label lands on the visible target in every
CLEAR frame, and in PARTIAL frames it correctly sits at the target's true CENTRE even where the
occluder covers that centre** — which is the behaviour the spec requires and the one an
"eyeball the blob" implementation would have got wrong.

---

## 5. Reused vs newly built, and every deviation

**Reused unchanged:** `geometry.py`'s conventions, transforms and `backproject`;
`geometry.T_link6_optical()` (the NOMINAL mount); `fk.left_base_to_link6` and its URDF parsing;
`bridge.action_space.training_envelope` for the 0.9 envelope; the P0.5 sweep's distance/region
sampling design; the deployed detector's thresholds; `test_pixel_centre_convention.py` as the
template it was described as.

**Extended (cited, not forked):** `geometry.project()` + `intrinsics_from_half_fov()` — one
projection site so nobody re-writes `fx·x/z + cx` again; `synthetic.render_sphere_view()` +
`Sphere` — the existing renderer draws a *planar* ArUco, and P2 cleanup §3 showed plane and
sphere sit at **opposite ends** of the depth-reduction error family, so testing a sphere label
chain on a plane would exercise only the easy case.

**Newly built:** `labels.py`, `depth_reduce.py`, `baseline_estimate.py`, the three test files,
the generator.

**Duplication introduced, and how it is checked rather than trusted:** `depth_reduce.erode4`
and `baseline_estimate.detect_red_blob` duplicate `p05_resolution_sweep.py`'s `_erode` and
`detect`, because that module launches a `SimulationApp` at import. Both are pinned by tests
that **extract the sweep's function from source with `ast` and assert agreement** — `erode4` on
50 random masks, `detect_red_blob` pixel-for-pixel on rendered frames at three ranges, including
that `full_mask_median` reproduces the sweep's own `depth` value exactly.

### Deviations from the brief and the contract, each stated at its site

| # | deviation | reasoning |
|---|---|---|
| 1 | **O3 (the physical target) was not resolved, yet frames were generated** — contract §15 step 1 says resolve it first | **No stored label passes through the depth image** (§4.3), so the chain verified here is shape-independent; the shape enters only the recovery baseline, reported per-assumption. O3 **does** block the 150 k main set, where the shape is in every frame the network sees. Re-flagged OPEN. |
| 2 | **Smoke set is 500 frames, not the contract's 5 000** | The brief specifies ~500 and this task's job is verifying the contract, not populating it. 300 CLEAR frames is above the brief's N ≥ 200. |
| 3 | **Rendered analytically, not by Isaac** | The brief's step 2 directs the round trip through `synthetic.py`. Consequence stated plainly in §6 — this is the single biggest limitation of the result. |
| 4 | **Target sampled in the OPTICAL frame; the world position is derived** | Sampling both ends independently has near-zero acceptance: a uniformly drawn posture in the 0.9 envelope almost never points the lens at a 0.15×0.25×0.20 m box, because pointing at it is what `v5-S` was *trained* to do. What the network sees is `p_cam` alone, so `p_cam` is the distribution that must be right. Overlap with the command box is **reported, not enforced** — and the number is **0/500** (§6). |
| 5 | **`MIN_CORE_RADIUS_PX = 1.0` added to P2's `0.20×`** | §1.1 — `0.20×` alone degenerates below one pixel at 154×112. |
| 6 | **`z_near = 0.10 m` (O5) decided, not left open** | `STAGE0 §7.1–7.2` declares `‖point_cam‖ ∈ [0.10, 2.00]`; labelling a 0.04 m target `in_frustum` asserts visibility for a range the consumer is not defined to accept. One constant; not exercised by this set. |
| 7 | **The P0.6 tripwire was rewritten, not deleted** | `test_stage0_contract.py:485` fired on the day a frustum labeller appeared, exactly as designed. It now (a) pins the labeller set to `["labels.py"]` so a *second* one is a deliberate decision, (b) asserts on the **AST** that the labeller never reaches for `RuntimeCalibration` — §7.7's third master — and (c) asserts behaviourally that it still **disagrees** with the 55° cone. Checked on the AST, not by grep, because the module's docstring explains why it does not import that module and a substring check trips on the explanation. |

---

## 6. What is NOT decided or built — P4 inherits this

**The one to read first.** The smoke set is rendered **analytically**. It verifies the label
chain — frames, conventions, projection, the pixel-centre rule, the frustum/regime labeller,
the visibility mechanism, the depth reduction — and it does **not** touch Isaac's renderer,
PhysX, the `distance_to_image_plane` annotator, anti-aliasing, or the render-time pose
recomposition. **Contract §12 tests 1, 4 and 5 are renderer tests and remain OPEN**, and
`cam_pose_residual_mm` is written as 0.0 as a placeholder — in an analytic renderer the
render-time pose *is* the planned pose, so the P0.5 tripwire cannot fire there. The first thing
P4 should do is run the same generator against the Isaac path and compare; §2.1 shows the two
already agree on geometry, so a disagreement would be a *renderer* defect, cleanly localised.

| # | open item | status |
|---|---|---|
| **O1** | `τ_lo = 0.10`, `τ_hi = 0.90` | **still OPEN, smoke-only.** P2 contains no occluded frame and neither does this task's brief. They need an occlusion sweep. `assets/foliage_gen/`'s `occlusion_bias` knob remains the ready-made source. |
| **O3** | the physical target — sphere / ArUco / fruit | **still OPEN and now blocks the main set.** The 500-frame set used the 25 mm sphere. |
| **O6** | the reduction radius under **real** depth noise | **still OPEN, and §4.3 sharpens why.** On a noiseless renderer `centre_pixel` is only 5 % behind `core_median` on median error; the 28 % p95 gap is the only thing separating them. Real ZED depth noise is what the floor is actually for, and it has not been measured. |
| **O4, O5, O7, O8** | ZED vertical FOV; `z_near`; the confidence/P6 gap; the 13-way mount duplication + the 0.15 m prior-frame defect + the 5.8 % `fx` error | O5 decided (§5); the rest unchanged. **The label generator is now the 14th consumer of the mount constant** — as P1 predicted it would be — though it reads the tested `geometry.py` copy. |

**Three limitations of this specific set, which are mine and not inherited:**

1. **All 59 occluded-HIDDEN frames are `visible_fraction = 0.000` exactly.** So "0/125 HIDDEN
   detected" is *trivially* true, not a measured false-positive rate. The set contains no
   near-threshold occlusion (a target down to 1–2 visible pixels), which is precisely the
   regime a confidence head or a `τ_lo` decision would need. P4's set must sample the
   `visible_fraction → 0` approach deliberately.
2. **0 of 500 target placements fall inside the v3/v5-R/v5-S `right_ee_pose` command box**
   (frame-converted through the URDF's `left_base_joint` offset, so the comparison is legal —
   that same 0.15 m is the still-open prior-frame defect). This is the deviation-4 trade made
   visible: a uniform-posture smoke set is **off-distribution for placement**, and it is exactly
   why contract §8 makes frozen-v3 teacher rollouts 40 % of the main set. Do not skip that
   source on the grounds that this set worked.
3. **Regimes are i.i.d. within an episode**, where a real rollout loses the target in *runs*.
   Episode structure exists here only to make the 80/10/10 split integrity checkable. Teacher
   rollouts carry the temporal statistics for free.

**Also not built, deliberately, and correctly out of scope:** any network, any training, the
full dataset, confidence/uncertainty labelling (P5), anything involving foliage, and any real
camera image.

---

## 7. One decision owed before P4 generates at scale

**O3.** Everything else on the list is either decided, deferred with a stated reason, or needs
an experiment P4 owns. O3 needs a call, and §14.1 of the contract already lays out its real
shape: the end goal is the fruit (r = 0.02–0.035 m, bracketing today's 0.025 m sphere), the
ArUco is an interim *deployment fiducial* rather than the task target, and resolving toward the
fruit would also unblock O1 by supplying genuine rendered occlusion. The cost the contract
flags — multiple fruit in frame is an identity/association problem the single-target schema in
§3 does not model — is unchanged and unpriced.
