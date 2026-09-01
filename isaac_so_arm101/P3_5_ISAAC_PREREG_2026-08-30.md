# P3.5 — Isaac replication: pre-registration

**Written before the run.** The step is the one the visual audit defined
(`HANDOFF_P3_visual_audit_2026-08-30.md` §11) and nothing more: a ~500-frame replication of the
P3 smoke set through the Isaac path, same label generator, same intrinsics, same regime
mechanism, real scene, the housing decision re-made explicitly, and the same gates re-run.

Script: `scripts/vision/p3_isaac_replication.py`. Output: `p3_results/isaac/`.

---

## 1. What is inherited unchanged, and why that IS the pre-registration

**The six gates are not re-derived. They are imported** — literally, from
`p3_generate_smoke_dataset.GATES` — so the bars cannot be quietly adjusted to fit a renderer.

| # | gate | bar | origin |
|---|---|---|---|
| G1 | 3-D p95 | ≤ 6.690 mm | 1.5 × P2's 4.460 mm |
| G2 | 3-D median | ≤ 4.739 mm | 1.5 × P2's 3.159 mm |
| G3 | bearing p95 | ≤ 0.3721° | 1.5 × P2's 0.2481° |
| G4 | range p95 | ≤ 6.444 mm | 1.5 × P2's 4.296 mm |
| G5 | mean signed du, dv | \|·\| ≤ 0.15 px each | P2 fixed: +0.009/+0.008; defect: −0.49 |
| — | early abort | median ≤ 9.5 mm | contract §10, 3 × the P2 floor |

The 1.5× margin was justified in `P3_LABEL_SPEC_AND_PREREG` §7 as covering **two** changes from
what P2 characterised: a different depth reduction, and a different renderer. This run removes
the second of those, so if anything the bars are now looser than they need to be — which is why
§3's directional predictions, not the gates, are the part that can actually catch a defect.

## 2. New bars, registered here

| # | gate | bar | reasoning |
|---|---|---|---|
| **G6** | worst `cam_pose_residual_mm` over the run | **≤ 1.0 mm** | Contract §7.2's PROVISIONAL bound. P2's fixed pipeline achieved 0.1803 mm across 1200 poses; the frozen-pose defect was 17.244 mm. 1.0 mm is 5.5× the achieved value and 17× below the defect, so it separates them cleanly. **This is the first run in which this number means anything** — in the analytic renderer it was a placeholder 0.0 and the P0.5 tripwire could not fire. |
| **T1a** | mean target colour, R vs max(G, B) | **R > max(G,B) + 20** | Contract test 1, channel order. A BGR swap makes B dominate on a `(1.0, 0.05, 0.05)` target; the margin cannot be straddled. |
| **T1b** | `z_meas / z_analytic`: median at bearing > 35° minus median at bearing < 15° | **\|drift\| ≤ 0.05** | Contract test 1, depth annotator. `distance_to_camera` is larger than `distance_to_image_plane` by 1/cos(bearing): measured on this geometry, the ratio is **1.0038 at 5° and 1.4142 at 45°**, a drift of **+0.41** against a 0.05 bar. Tested as a TREND because a single-point comparison cannot distinguish ray length from a depth bias. |
| **abort** | live `K` vs `labels.default_intrinsics()` | max \|ΔK\| ≤ 0.05 | Contract test 3, against the camera rather than the config. The run aborts before rendering anything if the resolution did not propagate to the intrinsics. |
| **abort** | settle tail motion | ≤ 0.02 mm/step over the last 50 of 180 steps | The P0.5 blocker's own gate, on finite-differenced optical-origin motion — never `data.joint_vel`, which is frozen non-zero at rest and can never converge. |

## 3. Directional predictions — recorded now, NOT gates

These are what would actually catch a broken path, because §1's bars are loose for this run.

1. **3-D median should land between the analytic 1.603 mm and P2's 3.159 mm.** Rationale: same
   renderer as P2 (so bearing, which is quantisation-driven, should return to ≈ P2's 0.1214°),
   but a better depth reduction (so range should beat P2's 2.760 mm). **If the median exceeds
   P2's 3.159 mm, something in the new path is wrong even though G2 would still pass at 4.739.**
2. **`full_mask_median` range median should land within ±25 % of P2's 2.760 mm.** This is the
   contract's step-8 comparison with the estimator matched *and* the renderer matched, so it
   should be tighter than the analytic run's 0.85 ratio. A miss here is a scene/lighting/detector
   difference, not a geometry difference.
3. **`footprint_ratio` (rendered unoccluded target px ÷ analytic footprint) should be < 1.0.**
   Shading darkens the limb and the colour threshold trims partially-covered edge pixels. The
   *value* is a measurement; only the sign of the deviation is predicted.
4. **Structure fraction must be non-zero**, unlike the analytic set's exact 0.00 %. With the
   housing HIDDEN, P2's saved 154×112 figures measured **6.4 %** non-target structure; with the
   housing VISIBLE, P2's own note puts the housing alone at **44.7 %**. If `--housing both`
   reports ≈ 0 % for either mode, the housing prim was not found and the flag did nothing.
5. **The achieved regime mix will drift from 60/15/25**, because occluders are *planned*
   analytically and `visible_fraction` is *measured* from the Isaac two-render ratio. The drift
   is itself the analytic-vs-rendered occlusion agreement, and it is reported rather than
   corrected.

## 4. Deviations from the analytic run, each forced and each stated at its site

| # | deviation | reason |
|---|---|---|
| 1 | **One settled posture per episode**, not a per-frame random walk | Settling is ≥ 180 steps and the P0.5 lesson forbids shortening it. 50 postures × 10 placements instead of 500 postures. Reduces posture diversity to 50; the gates are per-frame geometry, so they are unaffected. |
| 2 | **Occluder radius fixed at 0.045 m** (analytic run drew U(0.03, 0.06)) | A spawned USD sphere's radius is baked at spawn. Apparent size is still varied through the distance along the ray, the same knob the analytic planner uses. Verified offline: 40/40 PARTIAL plans still land inside the τ band at the fixed radius. |
| 3 | **`visible_fraction` is the two-render ratio** \|target px with occluder\| ÷ \|target px with occluder parked\| | Contract §5.2 method (a) as literally written. **Limitation:** the robot is present in *both* passes, so this measures occluder-only occlusion; robot occlusion and edge clipping are carried separately by `footprint_ratio`. The analytic run's denominator ignored image bounds and could therefore fold clipping into the same number; this one cannot. |
| 4 | **`--housing` is REQUIRED with no default** | The audit's §6 finding. P2's hide was a measurement decision; inheriting it silently into a training-facing set is exactly what the audit said not to do. |

## 5. What this step still does NOT close

Unchanged and explicitly out of scope, so the result cannot be over-read:

* **O3** — the physical target is still the 25 mm sphere; the fruit/ArUco decision is untouched.
* **O1** — `τ_lo`/`τ_hi` remain 0.10/0.90 with no occlusion sweep behind them.
* **O6** — depth is still noiseless sim depth; the reduction radius under real ZED noise is unmeasured.
* **Target distribution** — this run samples `p_cam` the same way the analytic one did, so the
  0/500-in-command-box finding stands. Fixing it is contract §8's teacher/sweep/random sources at
  main-generation time, and the audit deliberately kept it out of the minimum step.
* **The colour shortcut** — still one red target and one green occluder, still no semantic mask
  stored. A main-set design decision, not a validation blocker.

## 6. Offline dry-run completed before launch

Everything except the render path was exercised against the existing analytic dataset:
imported names (10/10), the left 0.9 envelope (`factor 0.9`, `urdf:left`), the five pure helpers
lifted by AST and run on real frames, `_plan_occluder` accepting 40/40 PARTIAL and 20/20 HIDDEN
plans at the fixed radius, the `_footprint_px` signature, the empty-set guards, and the T1b
arithmetic. Offline suite unchanged at **351 passed**.
