# STEP 24 — LD-1: the visibility label now counts the robot's own links. All 15 known frames reclassify, and the defect's real population is **22, not 15**

Task: fix the visibility-fraction label so the robot's own geometry occludes, validate offline
on the existing pilot manifest, do not regenerate or retrain. That is what was done.

---

## 1. THE MECHANISM — it was not a missing occluder set, it was a cancelling denominator

The pinned fix assumed `visible_fraction` is a silhouette/depth test against a list of scene
occluders, and that links simply were not on the list. **That is not how it was implemented,
and the distinction changes the fix.** `p3_isaac_replication.py` measured `vf` as a ratio of
two *renders*:

```
vf = n_target_px(frame as rendered) / n_target_px(second render, scene occluder parked)
```

The robot is present in **both** passes. Self-occlusion therefore does not go uncounted — it
**cancels exactly**. A target 90 % hidden behind the arm with a rim showing contributes the
same rim to numerator and denominator and scores `vf = 1.000`. The source even says so, at the
site (`# LIMITATION, stated: the robot is present in BOTH passes...`), and carries the missing
factor in a *diagnostic* column, `footprint_ratio = n_unoccluded_px / n_analytic_px`, which was
measured every frame and never folded into the label.

The analytic path in `synthetic.render_sphere_view` had it right all along: a pixel is target
only where the target is hit **and nothing is nearer**, over a denominator with every occluder
removed. LD-1 is the Isaac path diverging from that reference, not an incomplete occluder list.

**Consequence for the pinned instruction.** "Silhouette-test the robot's own link meshes at the
settled posture" was not implemented as written: it would require FK plus a mesh rasteriser —
a second occlusion algorithm, which the same instruction forbids. The rendered **depth buffer**
already contains every link at the settled posture, correctly z-ordered, so the one test that
was already the reference implementation was pointed at it instead.

## 2. THE FIX — `synthetic.visible_fraction_from_depth`

`src/isaac_so_arm101/perception/synthetic.py`, one function, called from
`p3_isaac_replication.py` in place of the two-render ratio:

```python
vf, n_vis, n_footprint = synthetic.visible_fraction_from_depth(sphere_cam, depth, K)
```

It runs the **same** nearest-surface rule over the **same** `_sphere_depth_on_grid` silhouette
and the **same** `_footprint_px` denominator that `render_sphere_view` uses. The only change is
the occluder source: the whole depth buffer, so links and scene objects occlude through one
implementation. A pixel with no return (NaN, or non-positive) cannot occlude.

`DEPTH_OCCLUSION_TOL_M = 0.010` absorbs depth quantisation (the pilot stores float16, ~1 mm at
1 m) and sub-pixel analytic-vs-rasterised disagreement at the rim. **It is not a tuning knob:
the pilot's regime assignment is bit-identical for every tolerance in 5–20 mm**, because the
LD-1 occluders sit 82–707 mm nearer, one to two orders outside the band.

Nothing else moved. Frame, units, target size, `TAU_LO`/`TAU_HI`, `classify_regime` — untouched.
The old ratio is retained as the diagnostic column `vf_two_render`, and `n_visible_px_depth` is
added, so a regenerated manifest carries both readings.

**Denominator note, measured not assumed.** `_footprint_px` counts past the image boundary, so
the adopted function folds edge-clipping into `vf` the way the contract's own docstring says it
should ("a half-clipped target already scores ~0.5 with no special case") — where the old Isaac
ratio did not. This is a second axis, so it was checked separately: **an in-image denominator
gives the identical 30 regime changes on all 5,000 frames.** No pilot frame clips. The choice
is free here and is made to match the analytic reference; at main-set scale it may not be.

## 3. VALIDATION — offline re-label, 5,000 frames, no Isaac

Pure re-labelling from the stored manifest + `depth` + `point_cam_star` + `T_world_optical`.
No renderer, no SimulationApp. **7.6 s for 5,000 frames** on CPU.

### 3.1 The 15 LD-1 frames — **all 15 reclassify**, 3 to HIDDEN and 12 to PARTIAL

The STEP22 §2.4 criterion (old CLEAR, GT-pixel depth > 20 mm nearer than the target's near
surface) reproduces **exactly 15** frames with the stated split census (train 11 / val 2 /
test 1 / ood 1), which confirms the same population is being addressed.

| frame | ep | step | split | vf_old → vf_new | regime | sil px | occluder (mm nearer) |
|---|---|---|---|---|---|---|---|
| 393 | 39 | 3 | train | 1.000 → **0.031** | CLEAR → **HIDDEN** | 163 | 241 |
| 602 | 60 | 2 | train | 1.000 → 0.212 | CLEAR → PARTIAL | 165 | 212 |
| 608 | 60 | 8 | train | 1.000 → 0.398 | CLEAR → PARTIAL | 166 | 209 |
| 977 | 97 | 7 | train | 1.000 → 0.136 | CLEAR → PARTIAL | 66 | 219 |
| 1589 | 158 | 9 | ood | 1.000 → 0.307 | CLEAR → PARTIAL | 202 | 175 |
| 1641 | 164 | 1 | train | 1.000 → 0.319 | CLEAR → PARTIAL | 182 | 143 |
| **2014** | 201 | 4 | **test** | 1.000 → **0.039** | CLEAR → **HIDDEN** | 155 | 224 |
| 2292 | 229 | 2 | train | 1.000 → 0.343 | CLEAR → PARTIAL | 67 | 405 |
| 2294 | 229 | 4 | train | 1.000 → 0.148 | CLEAR → PARTIAL | 169 | 224 |
| **2763** | 276 | 3 | train | 1.000 → 0.162 | CLEAR → PARTIAL | 37 | 648 |
| **2768** | 276 | 8 | train | 1.000 → 0.343 | CLEAR → PARTIAL | 35 | 654 |
| **3252** | 325 | 2 | train | 1.000 → 0.389 | CLEAR → PARTIAL | 36 | 563 |
| 3665 | 366 | 5 | val | 1.000 → **0.069** | CLEAR → **HIDDEN** | 29 | 634 |
| 4277 | 427 | 7 | val | 1.000 → 0.103 | CLEAR → PARTIAL | 29 | 707 |
| 4955 | 495 | 5 | train | 1.000 → 0.197 | CLEAR → PARTIAL | 66 | 428 |

Bolded frames are the ones STEP23 §5 named: **2014**, the test-set false claim that set Gc1's
floor, now HIDDEN; and **2763 / 2768 / 3252**, the three train frames the confidence head
claimed at `c_hat` 0.95–1.00 with 777–913 mm error, now PARTIAL at `vf` 0.16–0.39.

Twelve land in PARTIAL rather than HIDDEN because a rim genuinely is visible — `vf` 0.10–0.40
is the honest reading, and `position_weight` scales those frames down by `vf` rather than
zeroing them.

### 3.2 Regression check on the other 4,985 — **15 change, and the reason splits perfectly**

30 regime changes in 5,000. 15 are the LD-1 set. The other 15 separate cleanly on
`has_occluder`, with no overlap in effect size:

**(a) 7 frames, `has_occluder = False` — LD-1 cases the §2.4 criterion MISSED.** No scene
occluder exists in these frames, so anything nearer is necessarily robot geometry. Confirmed:
the occluding pixels are neutral grey (mean RGB 175–236, not the red target, not the green
occluder) at 0.039–0.213 m, most inside `NEAR_FIELD_M = 0.15`.

| frame | split | vf_old → vf_new | regime | occluder (mm nearer) |
|---|---|---|---|---|
| 883 | ood | 1.000 → 0.692 | CLEAR → PARTIAL | 137 |
| 1647 | train | 1.000 → 0.765 | CLEAR → PARTIAL | 337 |
| 1781 | train | 1.000 → 0.645 | CLEAR → PARTIAL | 160 |
| 2362 | train | 1.000 → 0.494 | CLEAR → PARTIAL | 201 |
| 3891 | train | 1.000 → 0.562 | CLEAR → PARTIAL | 90 |
| 4279 | val | 1.000 → 0.730 | CLEAR → PARTIAL | 267 |
| 4378 | train | 1.000 → 0.599 | CLEAR → PARTIAL | 195 |

**These are not discrepancies — they are the fix working, and they revise the defect's size.**
STEP22 §2.4 sampled a *single* pixel, the GT centre, at a 20 mm cut. It therefore only catches
self-occlusion that covers the centre. These seven are occluded at the **periphery**: 24–51 %
of the silhouette behind the arm while the centre pixel is still on the target. **The pilot's
true LD-1 population is 22 of 5,000 (0.44 %), not 15 (0.30 %) — a 47 % undercount** in the
number that was used to size the risk.

**(b) 8 frames, `has_occluder = True` — threshold-boundary crossings, |Δvf| ≤ 0.063.** All sit
within ~0.01 of a τ. Six cross down, **two cross up** (3818 PARTIAL → CLEAR at 0.899 → 0.901;
4816 HIDDEN → PARTIAL at 0.094 → 0.109), which is why the change is not monotone: the fix
changes the measurement *basis* (rendered red-blob ratio → analytic-silhouette depth test), not
only the occluder set. On silhouettes of 29–71 px one pixel is 1.4–3.4 % of `vf`, so the two
bases disagree by 1–3 px and a frame already balanced on τ tips either way. Expected and benign;
worth pre-registering that τ-adjacent frames are basis-sensitive before the main set.

### 3.3 The 4,970 unchanged frames — CLEAR and HIDDEN do not move at all

| old regime | n | \|Δvf\| p50 | p95 | max |
|---|---|---|---|---|
| CLEAR | 2,976 | 0.0000 | 0.0000 | 0.0870 |
| PARTIAL | 679 | 0.0069 | 0.0321 | 0.6031 |
| HIDDEN | 1,315 | 0.0000 | 0.0000 | 0.0385 |

The change is confined to PARTIAL, which is where a scene occluder already sits and the two
bases genuinely differ. The two largest (1243: 0.720 → 0.117; 361: 0.769 → 0.182) are frames
carrying self-occlusion **on top of** the scene occluder — the fix deepens them inside the same
band without crossing a threshold.

Regime census: CLEAR 3,004 → 2,977 · PARTIAL 680 → 705 · HIDDEN 1,316 → 1,318.

### 3.4 Synthetic unit test — `tests/test_link_occlusion.py`, 14 tests, all pass

Same shape as the line-368 sphere test. A sphere on the optical axis has a circular silhouette
of known radius `f·R/√(Z²−R²)`; a half-plane nearer than it occludes a circular-segment area
that is analytic, so the cut for any target fraction is solved by bisection and `vf` must equal
`1 − fraction`. **Tolerance stated at 0.005; observed worst error 1.0e-4** over the sweep, set
by pixel discretisation along the chord (silhouette 20,960 px).

| occluded | expected vf | computed vf | error |
|---|---|---|---|
| 0 % | 1.00000 | 1.00000 | 0 |
| 25 % | 0.75000 | 0.75010 | 1.0e-4 |
| 50 % | 0.50000 | 0.50000 | 0 |
| 75 % | 0.25000 | 0.24990 | 1.0e-4 |
| 100 % | 0.00000 | 0.00000 | 0 |

Four supporting tests, each one-axis: the OLD two-render convention on the identical scene
returns **1.0 at every occlusion fraction** (the defect, pinned so a revert cannot pass
silently); the depth-buffer route reproduces `render_sphere_view`'s own `vf` when fed that
renderer's depth buffer (one implementation, not two); NaN does not occlude; a farther surface
does not occlude; and the 10 mm tolerance is a quantisation band, not a blind spot — a surface
half a tolerance nearer leaves `vf > 0.99`, two tolerances nearer drives it below 0.01.

Full perception suite: **185 passed, 3 xfailed, 1 failed**. The failure is
`test_calibration.py::test_solve_hand_eye_recovers_ground_truth_noiseless` (tsai 1.368 mm vs a
1.0 mm bar) and is **pre-existing** — verified by stashing all three changed files and running
it again, identical failure. Untouched by this task.

## 4. WHAT IS NOW OPEN

1. **Regeneration is NOT done** — as instructed. The pilot on disk still carries the old labels;
   nothing was retrained. The fix is in the generator for the next run.
2. **The risk was sized on 15 and the number is 22.** STEP23 §5's train/held-out split (11 train
   / 4 held-out, 9 of 11 memorised) rests on the undercount. The seven newly-found frames are
   5 train / 1 val / 1 ood; whether the head memorised those too is measurable on the existing
   checkpoints and is not answered here.
3. **τ-adjacent frames are basis-sensitive** (§3.2b). Two frames crossed *upward*. Worth a
   pre-registered note before the main set, not a fix.
4. **Edge clipping** (§2, denominator note) is a real second divergence from the contract's
   stated intent that costs nothing on the pilot. It is now folded in by the adopted function;
   flagged because it could bite at main-set scale where targets may clip.

## 5. WALL-CLOCK

Offline re-label 7.6 s (5,000 frames, CPU). Test suite 5.2 s. Tolerance/denominator sensitivity
sweeps 4 × 5,000 frames, ~2 min. No GPU, no Isaac, no rendering.
