# P2 cleanup — CSVs regenerated, KAPPA sanity-checked, one decision owed. P2 CLOSED.

Three items, no new experiments beyond the authorised CSV regeneration. Nothing committed.

---

## 1. CSVs regenerated — they match the close-out EXACTLY

All three CSVs re-run with the fixed detector (`p05_resolution_sweep.py:526`, `+0.5` px on
both axes). ~10.5 min, three runs, all exit 0. Pre-fix copies preserved at
`p05_results/run2_prefix/`.

**The fix is in the data.** Mean signed pixel offset, detected minus projected truth:

| resolution | mean du | mean dv | (pre-fix) |
|---|---|---|---|
| 98×70 | +0.0061 | +0.0075 | −0.4939 / −0.4925 |
| 154×112 | +0.0093 | +0.0080 | −0.4907 / −0.4920 |
| 224×168 | +0.0115 | +0.0058 | −0.4885 / −0.4942 |
| 308×224 | +0.0157 | +0.0096 | −0.4843 / −0.4904 |
| 448×322 | +0.0242 | +0.0143 | −0.4758 / −0.4857 |
| 518×294 | +0.0325 | +0.0148 | −0.4675 / −0.4852 |

The small positive residue that grows with resolution is the already-characterised
planning-frame-vs-live-frame offset (0.3859 mm at 0.5 m, constant in metres — so linear in
pixels), not a leftover of the defect.

**Every published number reproduces.** `p05_results/verify_regenerated.py` recomputes the
close-out's §5 table from the regenerated CSVs with **no offset applied** and diffs against
the values as published:

    42 values checked (|bias|, 3-D med, 3-D p95, bearing med/p95, range med/p95 x 6)
    worst deviation: 0.0005 mm and 0.00005 deg
    tolerances:      0.02 mm / 0.002 deg
    -> PASS

    §6-v2 gate ratios  0.56 / 0.91 / 1.00 / 1.02 / 1.01 / 1.01   0/6 flagged   -> PASS
    control C1 (<=1.5 mm) worst 0.082 mm                                       -> PASS
    control C2 (<=0.5 mm) worst 0.070 mm                                       -> PASS

    OVERALL: PASS

This also **retro-validates the offline correction**: computing `+0.5` by hand on the
pre-fix CSVs and re-rendering with the fixed detector agree to 0.5 µm. The close-out's
argument that the correction was exact rather than approximate is now demonstrated, not
just reasoned.

**Close-out open item 2 is CLOSED.** `analyse_p05.py` still prints its own (uncorrected-era)
§6 model and its §10 verdict against the 3-D p95 — those tables are superseded by
`p05_corrected_gate.py`, which is the authoritative reading.

---

## 2. DECISION OWED — the same half-pixel convention in three other scripts

**Not applied. This section is the decision brief.**

The defect is `np.nonzero(mask)` → `.mean()`, which returns the mean of integer pixel
**indices** while projections use `cx = W/2` (pixel `i` centre at `i + 0.5`). Constant
−0.5 px on both axes, i.e. a lateral position error of `0.707 · Z / f_px`:

| context | f_px | error @0.5 m | @0.7 m |
|---|---|---|---|
| `target_pose_from_camera.py` / `static_depth_test.py` @320×240 | 112.03 | **3.16 mm** | **4.42 mm** |
| p05 98×70 (for scale — why the effect was so visible there) | 34.31 | 10.30 mm | 14.42 mm |
| p05 518×294 | 181.35 | 1.95 mm | 2.73 mm |

### Site A — `scripts/analysis/target_pose_from_camera.py:196` — **recommend FIX**

* Identical code to the defect just fixed. Same 3.16 mm @0.5 m error in its reported pose.
* **Blast radius is smaller than the close-out implied, and I was imprecise there.** I
  called it "the deployed-threshold reference"; what the P0.5 sweep reuses from it is the
  **threshold constants** (`>= 8 px`, the hard colour cut), which the sweep re-implements
  in its `strict` mode. It does **not** consume this centroid. Verified: the file is
  **never imported anywhere** — it is a standalone diagnostic — and the only reference in
  the codebase is a caption string in `analyse_p05.py:178`.
* **Nothing in the project's recorded numbers depends on it**, so fixing it changes no
  published result. It is a one-line fix that removes a 3.16 mm systematic bias from a
  diagnostic that exists to measure exactly that kind of bias.
* **Cost of not fixing:** the script is the natural tool for checking hand-eye on the rig,
  and 3.16 mm of built-in error against a hand-eye budget measured in millimetres is a
  meaningful fraction of what it would be asked to detect.

### Site B — `scripts/analysis/static_depth_test.py:437` (+ the `cv2` path) — **recommend FIX, low urgency**

* The `cv2 is None` fallback has the raw pattern; the primary path uses
  `cv2.connectedComponentsWithStats`, whose centroids use the same index convention, so
  **both branches carry it**.
* **No verdict changes. `PIXEL_GATE = 5.0 px`**, and the defect is 0.707 px — 14 % of the
  budget. Every recorded PASS stands, and the memory note "5 spheres sub-pixel" remains
  true (0.707 px *is* sub-pixel).
* What it does cost is margin: the script's ability to detect a small mount error is
  reduced by a constant 0.707 px of the 5 px it is allowed. The recorded "~2.5° blind spot"
  is slightly optimistic as a result — not enough to invalidate it, enough to note.

### Site C — `scripts/analysis/sim_camera_verification.py:275` — **recommend LEAVE**

* Used for render-diff change detection (`centroid_uv` of *changed* pixels). It is never
  compared against a projected ground truth, so a constant offset shared by both frames
  cancels. Fixing costs nothing but gains nothing.

**Recommendation: fix A and B, leave C, in one change with a comment pointing at
`HANDOFF_P2_closeout_2026-08-30.md` §1.** No re-run is owed for either — A's output is not
stored, and B's verdicts do not move. Say the word and it is a two-line edit plus a test.

---

## 3. KAPPA = 0.73 does NOT transfer off the sphere — do not use it in P4

Sanity check as requested, CPU-only. A direct numerical simulation of what the estimator
actually does — rasterise the front surface at pixel centres, erode 4-connected as
`_erode`, take the **median** depth over the core, back-project the centroid, add the
shape's own near-surface-to-centre correction.

**Step 1 — validated on the sphere first, where the answer is known:**

| resolution | n_core sim / measured | sim (mm) | measured (mm) | sim/meas |
|---|---|---|---|---|
| 98×70 | 1 / 2.2 | 0.000 | 1.294 | 0.00 |
| 154×112 | 9 / 11.5 | 1.615 | 2.540 | 0.64 |
| 224×168 | 25 / 32.7 | 3.176 | 3.432 | 0.93 |
| 308×224 | 69 / 71.9 | 4.326 | 4.074 | 1.06 |
| 448×322 | 149 / 171.4 | 5.236 | 4.662 | 1.12 |
| 518×294 | 213 / 237.2 | 5.341 | 4.859 | 1.10 |

Good for `n_core >= 25` (0.93–1.12), poor below it — the idealised mask has fewer core
pixels than the real shaded, colour-thresholded one. **So the simulator is a sound guide to
the mechanism and to relative behaviour across shapes, and is NOT a precise predictor at
98×70.** Read step 2 as ordering and orders of magnitude, not as calibrated values.

**Step 2 — the same estimator on other shapes (518×294, Z = 0.50 m):**

| shape | range error (mm) | implied KAPPA |
|---|---|---|
| sphere r = 25 mm | 5.341 | 0.92 |
| **flat disk, face-on** | **0.000** | **0.00** |
| **flat disk, tilted 30°** | **0.001** | **0.00** |
| **flat square, face-on** | **0.000** | **0.00** |
| **cube, face-on** | **0.000** | **0.00** |
| **cube, yaw 45°** | **15.899** | **2.73** |
| cylinder (curves in u only) | 2.325 | 0.40 |

("implied KAPPA" = what KAPPA would have to be for the sphere formula, evaluated with the
sphere's own `n_core`, to reproduce that shape's actual error.)

**Verdict: KAPPA is not a constant of the estimator. It is a property of the sphere.**
Implied values span **0.00 to 2.73** — a *planar* front face has no error at all, and a
cube presented corner-on is **3.7× worse than the sphere**, i.e. 2.2× worse than the term
KAPPA = 0.73 would predict. The quantity `R − sqrt(R² − ρ²/2)` is the sphere's **sagitta**;
for a plane the sagitta is zero, and the median of a linear depth ramp over a symmetric
mask is the centre value, which is why the *tilted* plane also lands at zero.

What **does** transfer is the mechanism: *median depth over an extended mask on a surface
that recedes from the camera*. The magnitude is set by the front surface's depth spread
across the mask, which is geometry-specific.

### 3.1 The shape-independent cure, quantified

Shrinking the neighbourhood the depth is reduced over (518×294, Z = 0.50 m):

| core radius | sphere err (mm) | cube-45° err (mm) | n px (sphere) |
|---|---|---|---|
| 1.00× (current estimator) | 5.341 | 15.899 | 213 |
| 0.75× | 2.480 | 10.479 | 113 |
| 0.50× | 1.128 | 7.816 | 49 |
| 0.30× | 0.556 | 5.181 | 21 |
| 0.20× | **0.138** | **2.576** | 9 |
| 0.10× | 0.000 | −0.000 | 1 |

**At 0.20× the sphere's error falls 39× and the cube's 6×, with 9 pixels still in the
median.** This needs no KAPPA and no shape model — it attacks the depth spread directly and
works for every geometry tested. The trade is depth-noise rejection: fewer pixels in the
median. That trade is the actual P4 design question, and it is a much better one than
"which KAPPA".

**Consequence for P4:** the close-out's recommendation stands and is strengthened — fix the
depth-reduction method rather than buying a bigger image. But **do not carry KAPPA = 0.73
into that work**, and do not build a sphere-sagitta correction into the estimator: for the
eventual leaf target, which is closer to a tilted/curled plane than to a sphere, the sphere
model would predict ~4.3 mm of error where the truth is nearer zero, and would *inject* the
error it was meant to remove. Reduce over a small neighbourhood instead.

---

## 4. Scope

* **Changed:** nothing in the harness this task (the `+0.5` fix landed in the close-out).
* **Regenerated:** all three CSVs + 54 frames, with the fixed detector.
* **Added:** `p05_results/verify_regenerated.py`; `p05_results/run2_prefix/` (pre-fix CSVs);
  this handoff. The shape simulator lives in the session scratchpad
  (`kappa_shapes.py`, `shrink.py`) — **not copied into the repo**, since it is a one-off
  argument, not tooling. Say if you want it kept.
* **Not changed, pending your decision:** the three other half-pixel sites (§2).
* Tests: perception suite **113 passed**. Nothing committed.

## 5. P2 is closed. Carried forward

1. **The §2 decision** — fix sites A and B, or not.
2. `analyse_p05.py` still prints the superseded §6 model and §10 verdict;
   `p05_corrected_gate.py` is authoritative. Worth reconciling before anyone reads the
   older tables as current.
3. KAPPA is sphere-only (§3). The P4 estimator should not use it.
4. From P1, untouched: the 13-way mount-constant duplication; the 0.15 m prior-frame
   mismatch; the real ZED's 5.8 % `fx` defect, which bounds sim→real transfer of every
   number in P2.

---

## APPENDIX (same day) — §2 decision taken: sites A and B FIXED, C left alone

Approved and applied. Three edits, each with a one-line pointer to
`HANDOFF_P2_closeout_2026-08-30.md` §1.

| site | file:line | change |
|---|---|---|
| **A** | `target_pose_from_camera.py:196` | `detect_targets` — `us.mean()/vs.mean()` → `+ 0.5` |
| **B1** | `static_depth_test.py:438` | `sphere_masks`, `cv2 is None` fallback — `xs.mean()/ys.mean()` → `+ 0.5` |
| **B2** | `static_depth_test.py:448` | `sphere_masks`, `connectedComponentsWithStats` — `cent[i][0]/[1]` → `+ 0.5` |
| **C** | `sim_camera_verification.py:274` | **unchanged**, as recommended |

**The cv2 branch needed the fix too, and that was verified rather than assumed:** on a disk
with an exactly known centre, `cv2.connectedComponentsWithStats` returns centroids
**bit-identical** to the `np.nonzero` index mean, both `−0.5` from truth. Pinned by
`test_cv2_connected_component_centroids_are_index_based_like_nonzero`.

**Tests:** `test_pixel_centre_convention.py` grows 3 → 6 (one AST check per fixed site plus
the cv2 behavioural check). Full offline suite **199 passed, 6.3 s**. `sim_camera_verification.py`
is deliberately *not* pinned by a test — doing so would obstruct a later decision to change it.

### No recorded number changes — confirmed, not assumed

* **Site A** — `target_pose_from_camera.py` is never imported and writes no artefact; the
  only codebase reference is a caption string in `analyse_p05.py:178` naming its *threshold*
  constants, not its centroid. Nothing stored to change.
* **Site B** — both gates re-checked against the real scene, and one subtlety the original
  §2 brief did not mention: the centroid is **rounded to an integer pixel** to sample depth
  (`ui, vi = int(round(u_act)), int(round(v_act))`), so `+0.5` can move the depth tap by up
  to one pixel per axis. Bounded on the actual `SPHERES` layout:

  | gate | tolerance | worst-case effect of the fix | margin used |
  |---|---|---|---|
  | `PIXEL_GATE` | 5.0 px | 0.707 px | **14.1 %** |
  | `DEPTH_GATE` | 10 mm | 1.855 mm (S3, range 0.823 m, √2 px diagonal tap move) | **18.6 %** |

  The tap **stays on the sphere for all five visible spheres** (smallest disk radius 4.09 px
  vs a ≤1.41 px move), so `z_meas` cannot fall to background. No gate can flip. Verdicts and
  the recorded "5 spheres sub-pixel" result stand.
* **P0.5 CSVs untouched** (16:23 / 16:27 / 16:30 — this session's regeneration). Neither
  fixed script feeds them.

**Nothing re-run. Nothing committed.** The residual cost noted in §2 — that site B's
recorded "~2.5° blind spot" was measured with 0.707 px of built-in offset — is now removed
going forward, but the recorded figure was not re-measured and remains as previously stated.
