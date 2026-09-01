# P4 prep — O3 decided, target sizing analysed, and a resolution split found in the live env

**Read this line first:** O3 is decided (the 5 cm red sphere), and the work below is a
*design* session, not an experiment — **every number in §3–§5 is ANALYTIC**, computed from
`labels.default_intrinsics()`, `synthetic._footprint_px` and the P2 floor model. Nothing was
rendered, nothing was trained, nothing was written to `p3_results/`. The precedent for
treating that as provisional is P3.5 itself, where the analytic renderer's verdict on
`core_percentile` was *reversed* by the real one.

We want a second opinion on the plan in §7 and the open questions in §8.

| artefact | where |
|---|---|
| the live viewer built this session | `scripts/analysis/live_centroid_view.py` **(new, untracked)** |
| what it consumes | `perception.{labels, geometry, baseline_estimate, synthetic}`, `p3gen._p_cam_in_frustum` |
| prior state | `HANDOFF_P3_5_isaac_replication_2026-08-30.md`, `P3_DATASET_CONTRACT_2026-08-30.md` |

Nothing committed. `v5-R`, `v5-S`, every checkpoint and every training constant untouched.

---

## 1. What was done this session

1. **Reviewed the P3.5 results** (both runs) against the report. No discrepancies found.
2. **Built `live_centroid_view.py`** — a GUI-only viewer that runs the P3.5 capture path live
   and draws, on the 154×112 sensor frame: the ground-truth projection (white `+`), the
   measured red-blob centroid (black `×`), and the recovered 3-D point reprojected
   (yellow `○`). Writes nothing to disk. Spheres re-place from the *imported*
   `p3gen._p_cam_in_frustum`, so the placements are the same design the sweep uses.
3. **Two P3.5 results reproduced independently** by that script, from freshly written settling
   code: `HOME SETTLE step12→converged = 17.244 mm` (exact match, third independent time) and
   `LIVE INTRINSICS max|ΔK| = 0.00000` — contract test 3, live.
4. **O3 decided** (§2).
5. **Analysed target sizing** (§3–§5) in response to two questions: what changes if the sphere
   shrinks, and how to handle a range of diameters.

## 2. THE DECISION TAKEN: O3 → candidate (a), the 5 cm red sphere

Taken deliberately, recorded here as the contract's implementation-order step 1 requires a
*written* decision. The reasoning, for the record:

* Candidates (b) planar ArUco and (c) fruit-on-foliage were considered. **(c) remains the
  stated end goal** and would also unblock O1 by supplying genuine rendered occlusion.
* (a) was chosen because everything measured so far is calibrated on exactly this target —
  `KAPPA = 0.73`, the 154×112 resolution optimum, the red-blob detector's reach, and the
  `+R along the ray` correction. Choosing (a) costs no re-derivation.
* **A separate argument, offered and worth challenging:** varying the target *size* without
  taking the rest of (c) — foliage, real occlusion, multiple instances, the identity/
  association problem the single-target schema does not model — buys the cost of (c) without
  its benefit. Either commit to (c) or stay clean on (a).

**Consequence:** O1 (`τ_lo`/`τ_hi`) stays OPEN and un-evidenced, because the occlusion source
that would have settled it comes with (c).

## 3. FOUND: the training env and the perception package disagree on resolution

| | resolution |
|---|---|
| `training/dual_piper_vision_env_cfg.py:88-89` | **98 × 70** |
| `perception/labels.py:68-69` | **154 × 112** |

This is implementation-order **step 2, still undone**. The labeller and the training renderer
are calibrated to different image sizes.

P2's closeout is explicit: **"Recommendation: do not train P4 at 98×70"** — its geometry alone
consumes half the error budget before any network, hand-eye or depth-noise error, and its
p95/median ratio is 3.2 against 1.4 at 154×112, driven by an 8.45 mm range p95.

**Blast radius checked, and it is small:**

* `CAMERA_WIDTH/HEIGHT` are referenced in exactly one place — lines 248–249 of the same file.
  Nothing else in `src/` or `scripts/` imports them (`diagnose_camera_render.py` defines its
  own unrelated local constants at 112×84).
* **`v5-R` and `v5-S` do not touch the vision env cfg at all.** `dual_piper_v5s_env_cfg.py`
  builds from `ManagerBasedRLEnvCfg` directly with no camera. Changing the camera resolution
  **cannot** affect the adopted `model_399` standard or its bit-determinism.
* `focal_length` is already *solved* via `_focal_length_for_half_fov` at line 243, not
  hand-set, so the step-2 gate condition holds structurally before the edit.

**Not changed.** Handed back as a two-constant edit for explicit approval.

## 4. ANALYTIC: what target size does

All at 154×112, `fx = 53.9160`. Footprint from `synthetic._footprint_px`.

### 4.1 Shrinking the sphere is strictly a loss at fixed resolution

| diameter | 0.30 m | 0.50 m | 0.75 m | 1.00 m | strict detector (≥8 px) reaches |
|---|---|---|---|---|---|
| **5 cm** (current) | 60 | 24 | 12 | 4 | ~0.75 m |
| 3 cm | 24 | 12 | 4 | 4 | ~0.50 m |
| 2 cm | 12 | 4 | 4 | **0** | ~0.30 m |

**Sphere size and resolution are the same knob** — footprint depends on `(R/Z)·f_px`, so
halving the radius is identical to halving the focal length:

* 3 cm sphere at 154×112 ≡ **5 cm sphere at 92×67**
* 2 cm sphere at 154×112 ≡ **5 cm sphere at 62×45**

Both below 98×70. To restore the footprint you would need 257×187 and 385×280 respectively.

Through the P2 floor model at 0.5 m:

| diameter | n_mask | bearing | range | total |
|---|---|---|---|---|
| 5 cm | 24 | 1.89 mm | 0.64 mm | **2.00 mm** |
| 3 cm | 12 | 2.68 mm | 1.10 mm | **2.89 mm** |
| 2 cm | 4 | 4.64 mm | 1.79 mm | **4.97 mm** |

**Counterintuitive and worth a check by the reader:** the *range* term also worsens. The core
radius hits its 1.0 px floor in all three cases, so ρ is identical; with ρ fixed, a smaller
sphere presents more curvature over the same disk, so `KAPPA·(R − √(R² − ρ²/2))` grows as R
shrinks. Both terms degrade. We believe this is right but it inverted our first intuition.

### 4.2 A 3–6 cm family: what breaks

**Labels do not.** `make_label` takes `target_pos_w` — the true centre. Radius never enters.

**The baseline does.** `recover_point_cam(rgb, depth, K, radius_m)` takes a *known* radius:

| | |
|---|---|
| assume the midpoint (22.5 mm), truth at either end of 15–30 mm | **7.5 mm** centre error |
| current total floor at 0.5 m | 2.00 mm |
| ratio | **3.8× the entire present budget** |

**A trap that would be easy to miss:** detectability correlates with size, which correlates
size with *regime* — the strict detector reaches ~0.50 m at 3 cm and ~1.00 m at 6 cm. Sample
size and distance independently and small spheres land disproportionately in HIDDEN, letting
the network learn "small blob ⇒ far" from the *sampling* rather than the geometry. The
proposed mitigation is to sample the (size × distance) grid **jointly**.

## 5. ANALYTIC: can the radius be estimated as an output?

### 5.1 It is observable, to about 0.6 m

| range | 3 cm | 4 cm | 5 cm | 6 cm | |
|---|---|---|---|---|---|
| 0.30 m | 24 | 44 | 60 | 88 | all four separable |
| 0.50 m | 12 | 16 | 24 | 32 | all four separable |
| 0.60 m | 4 | 12 | 16 | 24 | all four separable |
| 0.75 m | 4 | 4 | 12 | 16 | only 3 distinct |
| 1.00 m | 4 | 4 | 4 | 12 | **collapsed** — 3, 4, 5 cm identical |

### 5.2 But an estimated radius must not feed the centre

`centre = surface + R̂·ray` inherits the radius error **1:1**:

| range | 1 px of mask-radius error | → centre error |
|---|---|---|
| 0.30 m | 5.56 mm | 5.56 mm |
| 0.50 m | 9.27 mm | 9.27 mm |
| 0.75 m | 13.91 mm | 13.91 mm |

Against a 2.00 mm floor. Estimate-then-add trades a 7.5 mm *systematic* error for a ~4.6 mm
*random* one — better, and both bad.

**Proposed split:** a radius head on the **network** is safe (it regresses `point_cam`
directly, so there is no error-propagation path) and useful as a scale diagnostic. For the
**baseline**, fit the sphere instead — it uses all ~24 depth points *inside* the mask, which
carry ~`R` of depth relief from centre to limb, and solves centre and radius jointly. That is
P2's own recommendation: *"fit the sphere and solve for the centre instead of taking
near-surface + R. The last removes the term rather than shrinking it."* Open risk: a shallow
cap fit under real ZED depth noise is **O6**, unmeasured.

Note the head is degenerate at 5 cm-only (constant label). It lands with any size extension;
**`radius_m` in the schema lands now.**

## 6. Also surfaced, not acted on

**The sim↔real FOV gap is vertical and large:**

| | horizontal half-FOV | vertical half-FOV |
|---|---|---|
| sim @ 154×112 | 55.0° | **46.09°** |
| real ZED | 52.7° | **37.3°** |
| gap | +2.3° | **+8.79°** |

Matching pixel counts without matching FOV puts the same 3-D point on a different pixel in sim
and reality. **O4 is unreconciled** — `dual_piper_v5s_obs.py:94` says 37.3°, `STRATEGY_V2
§P0.6` says 36.4°.

**Depth downsampling is not RGB downsampling.** Box-averaging real ZED depth across a
discontinuity fabricates values reading between foreground and background — the same
flying-pixel mechanism that made `core_percentile` beat `core_median` on the real renderer.

**Throughput has never been measured.** `p05_results/p05_throughput.py` exists; there is no
`p05_throughput.csv`. So the cost of *regenerating* a main set — the number that should price
every "decide now vs decide later" question below — is unknown. It is a ~20-minute run.

## 7. The plan we propose, and want challenged

1. **`radius_m` into the label schema now**, before any generation, and per-instance R threaded
   through the occluder planner and `footprint_ratio`. Makes any later size extension a *data*
   change rather than a *contract* change. The current npz carries no radius field.
2. **Resolution 98×70 → 154×112** in the training env cfg (§3).
3. **Generate the main set at 5 cm only.**
4. **A small held-out 3/4/6 cm eval set**, and measure the trained network on it. That number —
   not an argument — decides whether multi-size training is needed.
5. **Radius head as an auxiliary output**, if and when sizes vary. **Sphere fit for the
   baseline**, at O6 time.
6. Housing-hidden **recorded as a decision**; the URDF optical-frame fix **filed as scheduled
   work**, not left as an implicit workaround.
7. `core_percentile` vs `core_median` **decided deliberately**, but off the critical path — see
   Q3 below.

## 8. Questions we actually want answered

1. **Is 5 cm-only right, or is multi-size from the start cheaper overall?** Our case rests on
   the claim that extending later is a data change if the schema carries radius. That claim is
   unpriced, because throughput was never measured (§6). Does that gap change the answer?
2. **Is the "size variation is a down payment on (c)" argument sound**, or is it too clever?
   It is doing a lot of work in §2 and it is the one step we are least sure of.
3. **`core_percentile` (10th) beat the adopted `core_median` by 19 % / 25 % / 1.8× on 301 real
   frames and lost on the analytic renderer.** We claim this does *not* gate dataset generation,
   because labels come from `make_label` (truth composed forward) and the reduction lives in
   `recover_point_cam` (the baseline), so switching changes no stored label. **Is that right?**
   If so it can be decided at O6; if we have missed a coupling, it blocks.
4. **Does the 8.79° vertical FOV gap (§6) belong to P4 or to P6?** It is a sim↔real transfer
   defect, but if the fix is to re-render the sim at the real camera's FOV, it lands *before*
   generation, not after. O4 must be reconciled either way.
5. **Should throughput be measured before any of this is committed?** It prices Q1 and Q3.
6. **Is anything in §4–§5 wrong?** It is all analytic, and P3.5's central lesson is that the
   analytic path missed what the renderer caught. §4.1's inverted range result is the specific
   claim we would most like checked.

## 9. Status delta

| item | was | now |
|---|---|---|
| **O3 — the physical target** | **OPEN, blocking** | **DECIDED: (a) 5 cm red sphere** (§2) |
| training-env resolution | assumed done | **FOUND at 98×70; step 2 undone** (§3) |
| `radius_m` in the schema | absent | **proposed, not implemented** |
| O1 `τ_lo`/`τ_hi` | OPEN | **OPEN, and now unlikely to close before (c)** |
| target / search distribution | OPEN | **OPEN, unchanged** — still the real blocker on the main set |
| O4, O6, the URDF housing geometry, throughput | OPEN | **OPEN, unchanged** |

**Nothing in §7 has been implemented.** No file in `src/` or `training/` was modified this
session; the only new file is the viewer in §1.
