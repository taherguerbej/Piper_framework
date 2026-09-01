# P3 Step 1 — the label specification, and the pre-registered pass/fail

**Written before any label was generated and before the round-trip was run at scale.**
Companion to `P3_DATASET_CONTRACT_2026-08-30.md` (APPROVED design baseline): that document
decides the dataset; this one states the LABEL precisely enough to implement, records the
decisions P3 takes on items the contract left OPEN, and fixes the numbers the results will
be judged against before those results exist.

---

## 1. What is being labelled

**The target's CENTRE position, as a 3-vector. Position only. Orientation is DEFERRED and is
not part of the label at this stage.**

Justified from the consuming code, not assumed (P1 inventory §2.1–2.2):

| consumer | what it reads | orientation? |
|---|---|---|
| `v5-S` | `target_bearing_cam` — unit `p_cam/‖p_cam‖` (`dual_piper_v5s_obs.py:145`) — and `target_range_norm` — `clip(‖p_cam‖/2.0, 0, 1)` (`:160`) | **no** |
| `v5-R` | `target_pos_rightbase` (`dual_piper_v5r_obs.py:99`), `ee_to_target_rightbase` (`:116`), `staleness` (`:137`), `confidence` | **no** |
| wire contract | `point_cam(3) · confidence(1) · valid(1) · route · disagreement_m · quality` (`STAGE0 §7.1`) | **no** |

No consumer reads a target orientation, so none is invented. The target is a sphere; its
orientation is not observable anyway.

**Not labelled at this stage, and why:** confidence (contract §11 recommends deferring the
head; the *label* `visible_fraction` is still stored so adding it later is a training change,
not a regeneration), staleness (a temporal property of the estimator, not of a frame).

## 2. The frame — CAMERA (ROS optical), and the reason is specific to this project

`geometry.py`'s documented convention, used unchanged: **origin at the left lens, `+X` image
right, `+Y` image down, `+Z` forward along the view axis.** Quaternions `(w,x,y,z)`.
Transforms `T_a_b` map `b`-expressed points into `a`.

A base-frame label would compose the label through `T_link6_optical`, baking the CURRENT
nominal mount into the learned weights. In this repository that is not a hypothetical cost:

* the mount constant exists in **13 copies with exactly one pair under test** (P1 §3.1), and
  the copy the sweep and every render check actually use is **not** the tested one;
* the real hand-eye solve (`scripts/hw/collect_handeye.py`) **has never been run**, so no
  file is confirmed against the ZED as physically bolted on;
* a 90° mount error in that same chain survived for months and was fixed 2026-08-14.

In the optical frame the mount enters only at the downstream camera→base conversion, which is
four lines (`adapter_estimate_to_rightbase`, `dual_piper_v5r_obs.py:52`) and is separately
correctable. `STAGE0 §7.1` already carries `point_cam` in the optical frame over the wire, so
this is also the choice that needs no adapter at all on the `v5-S` path.

**Considered and rejected:** base frame, on the argument that `v5-R` consumes
`right_base_link`. It does — but through that same four-line adapter, and `v5-R`'s input is
today a *parametric stand-in*, not this dataset. Labelling in base frame would trade a
correctable four-line conversion for an uncorrectable property of the weights.

## 3. Units and axis convention

**Metres, unnormalised**, fixed analytic scaling, never dataset statistics (contract §10 — so
sim and deployment cannot drift apart through a statistic). Axes exactly as §2. Intrinsics are
pinhole with no distortion in sim: `u = fx·x/z + cx`, `v = fy·y/z + cy`.

At the adopted **154×112**: `fx = fy = 53.9160 px`, `cx, cy = 77.0, 56.0`, horizontal
half-FOV 55.0°, **vertical half-FOV 46.09° (derived, not configured)**.

**Pixel centre**: pixel `i` spans `[i, i+1)` and its centre is at `i + 0.5`; `cx = W/2`
therefore lies on a pixel BOUNDARY. Every centroid built from `np.nonzero` or `cv2`
integer indices must have `+0.5` added before it meets `K`. This is P2's finding
(`HANDOFF_P2_closeout_2026-08-30.md` §1) and it is normative here.

One definition site: `geometry.project()` and `geometry.backproject()` are exact inverses for
`z > 0`; every consumer imports them rather than re-writing `fx·x/z + cx`.

## 4. The "target not visible" case

**A label for an invisible target is NOT a position and NOT zero.** Zero is a valid in-frame
position — it is the lens itself — and must never double as absence.

Absence is carried by two stored fields and one accessor:

| field | value when hidden |
|---|---|
| `regime` (uint8) | `HIDDEN = 2` |
| `visible_fraction` (float32) | `< τ_lo` (may be exactly 0.0) |
| `position_weight` (float32) | **exactly 0.0**, never a small weight |
| `point_cam_star` | still the geometric truth — see below |

`point_cam_star` remains stored for hidden frames, because in sim it is known exactly and is
needed for analysis (e.g. "how far outside the frame was it when we lost it"). **The
enforcement is on the loss-facing accessor, not on the stored field:**

```
labels.regression_target(records) -> (target (N,3), weight (N,))
```

returns `NaN` in the position of every row whose weight is 0. P4 applies it as
`loss = (weight * huber(pred, nan_to_num(target))).sum() / weight.sum()` — or any equivalent
that multiplies `weight` in BEFORE reducing. The reason for NaN rather than zero is the
failure mode this anticipates: a future loss author forgets the mask. With zeros that is
silent and the network quietly learns to guess a position for an absent target — the one
failure nothing downstream can catch. With NaN the first batch produces a NaN loss.

A test (`test_labels.py::test_ignoring_the_weight_changes_the_loss_materially` and
`::test_regression_target_hides_the_position_of_hidden_samples`) fails if the weight is ever
made decorative.

## 5. Where the depth/range component comes from

**The stored label's range does not come from the depth image at all.** It is simulator ground
truth composed forward through the render-time camera pose (contract §4.2/§4.3):

```
target_pos_w --[T_world_optical(render-time)]^-1--> point_cam*   [AUTHORITATIVE]
                                                      |-- project(K) --> (u*, v*)
                                                      \-- [2]         --> z*
```

The depth image is reduced only on the **recovery** side — the round-trip test, the
non-learned baseline, and any network depth route — by `depth_reduce.reduce_depth`:

> **median over the pixels of the (depth-valid) target mask that lie within
> `r_core = max(0.20 × r_mask, 1.0 px)` of the detected centroid**, where
> `r_mask = sqrt(n_mask/π)` is the mask's equivalent-area radius.

* `0.20 ×` is P2 cleanup §3.1's baseline-A value: at 518×294 it cut the sphere's reduction
  error **39×** (5.341 → 0.138 mm) and a cube-at-45°'s **6×** (15.899 → 2.576 mm), with 9 px
  still in the median. Shape-independent — it attacks the depth spread directly.
* **`1.0 px` is a floor P2 did not have to state, and it is the number this task adds.**
  P2 measured `0.20×` at 518×294, where the 25 mm sphere at 0.50 m is ~9 px in radius. At the
  adopted 154×112 the same sphere is `fx·r/Z = 53.916 × 0.025 / 0.5` = **2.70 px** in radius,
  so `0.20 × r_mask` is **0.54 px — below one pixel**, and the rule taken literally degenerates
  to the single centre pixel (P2's ablation B, no noise rejection at all). The floor keeps the
  4-neighbourhood (5 px for a radius-1.0 disk): the smallest core that can reject a single bad
  tap, chosen per the brief's rule that the error direction is *larger is worse*.
* **No `KAPPA` and no sphere-sagitta correction anywhere.** P2 cleanup §3 showed implied
  `KAPPA` spans 0.00 (any planar front face) to 2.73 (cube corner-on): it is a property of the
  sphere, not of the estimator, and for the planar ArUco the deployed estimator detects today
  it would inject ~4.3 mm of error where the truth is ~0.
* Separately and NOT the same thing: `radius_m`, the near-surface→centre offset along the ray
  (+0.025 m for the sim sphere, 0 for a plane). Shape-specific, exact in sim, applied in
  `baseline_estimate.recover_point_cam`. Contract §4.3 keeps these two apart deliberately.

Depth is `distance_to_image_plane` (the optical-frame **z**), never `distance_to_camera` (ray
length): `geometry.backproject` is only correct for z, and ray length would inflate error with
off-axis angle — exactly the signature a projection/FOV study would misattribute.

---

## 6. Decisions this task takes on items the contract left OPEN

Stated at their site, per standing rule 4.

| id | contract status | decision here | reasoning |
|---|---|---|---|
| **O5** `z_near` | OPEN, "no evidence either way" | **0.10 m** (working range), not 0.01 m (clipping) | `STAGE0 §7.1–7.2` declares `‖point_cam‖ ∈ [0.10, 2.00]`. Labelling a target at 0.04 m `in_frustum` would assert visibility for a point whose own interface says its range is out of support. Consequence stated: `in_frustum` is a SUPPORT boundary, slightly stricter than "renderable". One constant, `labels.Z_NEAR_M`; flip it to get the other reading. **Not load-bearing in this smoke set** — no frame samples inside 0.10 m. |
| **O2** `visible_fraction` method | PROVISIONAL, (a) recommended | **(a) mask coverage** | Implemented as in-image pixels where the target is the *nearest* surface, ÷ the count the same pose gives with occluders removed **and image bounds ignored**. The extended denominator is what makes edge-of-frame clipping fall out of the same quantity as occlusion, so HIDDEN covers "outside frustum", "fully occluded" and "clipped away" through one mechanism. Computed on the colour/instance mask, never on depth validity. |
| **O1** `τ_lo`, `τ_hi` | OPEN | **0.10 / 0.90, smoke-run only, NOT adopted** | P2 contains no occluded frame; there is no measurement behind these. Kept exactly as `STAGE0 §4.8` permits for a smoke run, and re-flagged in the handoff as still OPEN. |
| **O3** physical target | OPEN, blocks *generation* | **(a) the 25 mm red sphere for this smoke set; O3 stays open for P4** | Deviation from the contract's "O3 must be resolved before dataset generation", stated deliberately. The reason it does not block *this* set: **no stored label passes through the depth image** (§4.3), so the label chain being verified is shape-independent; the shape enters only the recovery baseline, which is reported per-shape-assumption rather than baked in. O3 does block the 150 k main set, where the shape determines what the network sees on every frame. |
| **O6** reduction radius under real depth noise | OPEN | unchanged — still open | Everything here is a noiseless renderer. Explicitly re-flagged. |

## 7. PRE-REGISTERED pass/fail — fixed before the numbers exist

**Reference floor** — P2's measured values at 154×112, corrected data, `HANDOFF_P2_closeout`
§5 (Isaac renderer, GT camera pose, full-mask median + `r_offset`):

| quantity | median | p95 |
|---|---|---|
| 3-D error | **3.159 mm** | **4.460 mm** |
| bearing | 0.1214° | 0.2481° |
| range | 2.760 mm | 4.296 mm |

**Gates.** Round-trip = compose the label forward from GT, render, recover through
`baseline_estimate.recover_point_cam`, compare. Evaluated on CLEAR frames, N ≥ 200.

| # | gate | bar | derivation |
|---|---|---|---|
| **G1** | 3-D **p95** | **≤ 6.690 mm** | 1.5 × P2's 4.460 mm p95 |
| **G2** | 3-D **median** | **≤ 4.739 mm** | 1.5 × P2's 3.159 mm median |
| **G3** | bearing p95 | ≤ 0.3722° | 1.5 × 0.2481° |
| **G4** | range p95 | ≤ 6.444 mm | 1.5 × 4.296 mm |
| **G5** | pixel-convention tripwire: mean signed `du`, `dv` | **\|·\| ≤ 0.15 px each** | P2's fixed harness gives +0.009/+0.008 px; the reverted half-pixel defect gives −0.49 px. 0.15 px is ~16× the fixed residue and 3.3× below the defect, so it separates them cleanly |

The 1.5× margin, stated rather than round: it covers the **two** things changed from what P2
characterised — a different depth reduction (small core vs full-mask median) and a different
renderer (analytic vs Isaac). It is not a tolerance chosen to be passed; see the directional
prediction below, which is the part that would actually catch a broken chain.

**Directional prediction, recorded now, NOT a gate.** The analytic renderer has no shading
gradient across the colour threshold, no anti-aliasing, no depth quantisation and no render
noise, so the round-trip **should come in BETTER than P2's Isaac numbers, not merely inside
1.5×**. If it lands near the gate rather than well under it, the gate passing is not
reassuring and the chain should be diagnosed before proceeding — most likely a frame
convention mismatch, a centroid convention slip, or the reduction neighbourhood sized wrong,
in that order of prior probability.

**Early-abort bar (contract §10):** CLEAR median 3-D error > **9.5 mm** (3 × P2's floor) ⇒
stop and diagnose the labels or the frames.

**Step 4 additionally pre-registers:**

* **Regime mix**: CLEAR ≈ 60 %, PARTIAL ≈ 15 %, HIDDEN ≈ 25 %, tolerance ±7 pp on each.
  Reasoning, from `v5-S`'s own evaluation rather than an arbitrary split: the adopted
  `model_399` checkpoint holds `in_view_frac` at **0.7786 static / 0.8081 moving**
  (`HANDOFF_stage3h_v5s_standard_2026-08-29.md` §gate) — against the **circular 55° cone**.
  The rectangular frustum is tighter (46.09° vertical), so an in-frustum fraction a little
  below 0.78 is the realistic figure; ~0.75 in-frustum, split 60/15, with the remaining 25 %
  hidden. A searcher with a working decoupling gate keeps the target visible **most, not all**
  of the time, and P4 cannot learn the visibility signal from an always-visible set.
* **Coverage**: the achieved range and bearing distributions must span the sampled bands
  (reported as a histogram/range summary, not asserted as "looks fine").
* **Visual check**: ≥ 10 frames saved with the projected label drawn on them.

## 8. Scope of this verification — what it does NOT establish

Stated here so it cannot be read as more than it is:

* The smoke set is rendered by the **analytic** sphere renderer added to `synthetic.py`, not
  by Isaac. It therefore exercises the LABEL CHAIN — frames, conventions, projection,
  reduction, regime — and **not** Isaac's renderer, PhysX, the `distance_to_image_plane`
  annotator, anti-aliasing, or the render-time pose recomposition that P0.5 got wrong.
  Contract §12 tests 1, 4 and 5 are *renderer* tests and are explicitly NOT closed by this
  task; contract implementation-order step 8 (compare the generator's floor against P2's
  Isaac numbers) is the step where the two paths must meet.
* Everything is sim. Real intrinsics error (the open 5.8 % `fx` defect), hand-eye error, ZED
  depth noise and detection on real texture are all excluded, and they bound how far any
  number here transfers.
