# P3.5 — the Isaac replication. Every gate PASSED and the run still failed to produce a usable dataset. That failure is the result.

**Read this line first:** the label chain is now validated against the real renderer — all seven
pre-registered gates pass, both directional predictions held, and the estimator-matched
cross-check against P2 came in *tighter* than the analytic run's. **But only 86 of a planned 300
CLEAR frames survived**, because once the real robot is in the scene it hides the target in
78 % of frames. The gates passed on a small, biased subsample. P4 cannot generate from this
configuration, and the reason is a measurement, not a bug in the label chain.

Task defined by `HANDOFF_P3_visual_audit_2026-08-30.md` §11; bars fixed in advance by
`P3_5_ISAAC_PREREG_2026-08-30.md`. Nothing committed. `v5-R`, `v5-S`, every checkpoint and every
training constant untouched.

| artefact | where |
|---|---|
| the script | `scripts/vision/p3_isaac_replication.py` **(new)** |
| pre-registration | `P3_5_ISAAC_PREREG_2026-08-30.md` |
| run 1 — housing VISIBLE | `p3_results/isaac_housing_visible/` (`isaac_smoke.npz`, `manifest.csv`, `report.json`, `overlays/`, `run.log`) |
| run 2 — housing HIDDEN | `p3_results/isaac_housing_hidden/` |

Reproduce: `env -u PYTHONPATH .venv/bin/python -u scripts/vision/p3_isaac_replication.py --housing visible --frames 500 --headless` (~5.5 min once the shader cache is warm; the first cold run costs ~15 min extra).

---

## 1. Three defects found before any result was read

The probe and the first two minutes of running paid for themselves.

| # | defect | how it showed | fix |
|---|---|---|---|
| 1 | **`_grab` re-wrote the COMMANDED `q_des` each frame instead of the SETTLED equilibrium.** The arm rests where gravity and the PD leave it, not where it was commanded, so every frame teleported it back to the un-sagged pose. | **G6 fired on episode 1: `cam_pose_residual_mm = 41.289` against a 1.0 mm bound.** | pin `robot.data.joint_pos.clone()` — the line `p05_resolution_sweep.py:646` already had, which I had reimplemented and got wrong. **41.289 → 0.744 mm.** |
| 2 | **3 of 4 planned targets landed underground.** The wrist camera sits at world z ≈ 0.19 m, so any downward-pointing posture puts a 0.30–0.75 m ray below the floor. Per-frame rejection would have silently lost whole episodes. | probe printout: ground clearance −0.238, −0.247, +0.047, −0.725 m | posture-level screen (20 trial placements, require ≥ 8 valid), with the acceptance rate reported |
| 3 | **`simulation_app.close()` does not terminate.** The probe finished its work in ~13 s then burned 20 minutes at ~2.4 cores in shutdown. | 20 min elapsed vs 13 s of actual work | flush stdout and `os._exit` after `report()` has written and closed every artefact |

**Defect 1 is the one that matters.** The G6 tripwire existed precisely because
`cam_pose_residual_mm` was a placeholder `0.0` in the analytic run and could never fire. On its
first real run it caught a genuine 41 mm pose error on the first episode. That is the single
strongest argument for having done this step at all.

## 2. Gates — all PASS (run 1, housing visible, n = 86 CLEAR)

| # | gate | measured | bar | |
|---|---|---|---|---|
| G1 | 3-D p95 | **4.011 mm** | ≤ 6.690 | PASS |
| G2 | 3-D median | **1.808 mm** | ≤ 4.739 | PASS |
| G3 | bearing p95 | **0.2255°** | ≤ 0.3721 | PASS |
| G4 | range p95 | **3.718 mm** | ≤ 6.444 | PASS |
| G5 | mean du / dv | **−0.0746 / −0.0398 px** | \|·\| ≤ 0.15 | PASS |
| G6 | worst `cam_pose_residual_mm` | **0.744 mm** | ≤ 1.000 | PASS |
| — | early abort | 1.808 mm | ≤ 9.5 | PASS |

**Both directional predictions held**, and they are the part that could actually have caught a
broken path:

1. Predicted: the 3-D median lands *between* the analytic 1.603 mm and P2's 3.159 mm — nearer P2
   on bearing (same renderer, same quantisation), better than P2 on range (better reduction).
   **Measured 1.808 mm. Held.**
2. Predicted: `full_mask_median` range median within ±25 % of P2's 2.760 mm, tighter than the
   analytic run's 0.85 ratio. **Measured 3.034 mm, ratio 1.099. Held, and tighter as predicted.**
   Bearing ratio 0.933.

**This is the contract's implementation-order step 8, closed.** Three independent paths — P2's
sweep, the analytic P3 generator, and this one — agree on the geometry to within 10 % on range
and 7 % on bearing with the estimator matched.

`cam_pose_residual_mm` at 0.744 mm is inside the bound but **4× P2's 0.1803 mm**, and that is
expected rather than alarming: P2 measured one home posture, these are random 0.9-envelope
postures carrying far more gravity torque through the single un-targeted step inside `_grab`.

## 3. Contract tests — three closed, one NOT EVALUATED

| test | status | evidence |
|---|---|---|
| **3** — intrinsics match the resolution, read from the **camera** not the config | **CLOSED** | live `fx = 53.9160` (expect 53.9160), `cx,cy = 77.00, 56.00`, `max\|ΔK\| = 0.00000`. The run aborts before rendering if this drifts. |
| **1a** — RGB is RGB, not BGR | **CLOSED** | mean target colour **R 214.3 / G 62.3 / B 62.3** |
| **1b** — depth is `distance_to_image_plane`, not ray length | **NOT EVALUATED** | needs CLEAR frames in both the < 15° and > 35° bearing bands. **Zero CLEAR frames below 15°** (§4), so the trend could not be formed. Reported as not-run, *not* as passed. |
| **4** — the label uses the render-time pose | **CLOSED** | the round trip in §2 *is* this test: composed forward through the pose recomposed after the step that produced each frame, recovered backward from pixels alone |
| **5** — no stale camera pose | **CLOSED** | `cam_pose_residual_mm` worst 0.744 mm; and the two forbidden sources are **422.7 mm** off the composed pose (median over 500 frames) — `cam.data.pos_w` and the camera prim's USD transform give the *identical* wrong answer, **even with `update_latest_camera_pose=True`** |

Also independently reproduced: `HOME SETTLE step12→converged = **17.244 mm**`, matching the
contract's recorded P0.5 defect magnitude **exactly**, from freshly written settling code on the
same home posture.

## 4. The result the analytic set could not have produced

### 4.1 The regime mix collapsed

| regime | wanted | got |
|---|---|---|
| CLEAR | 0.600 | **0.172** (86 frames) |
| PARTIAL | 0.150 | **0.044** (22) |
| HIDDEN | 0.250 | **0.784** (392) |

Traced through the manifest:

| planner wanted | render gave |
|---|---|
| CLEAR (300) | **HIDDEN 215**, CLEAR 85 |
| PARTIAL (75) | HIDDEN 52, PARTIAL 22, CLEAR 1 |
| HIDDEN (125) | HIDDEN 125 |

Of the 392 HIDDEN frames, only 61 are out-of-frustum (geometry, expected). **331 are in-frustum
but occluded — and 318 of those have ZERO unoccluded target pixels even with the planned
occluder sphere parked.** The robot hides the target before any planned occluder does.

### 4.2 Why: the housing occupies the middle of the image, always

| quantity (housing VISIBLE) | min | p25 | median | p75 | max |
|---|---|---|---|---|---|
| structure (finite depth, not target/occluder) | 61.6 % | 62.3 % | **73.0 %** | 85.5 % | 100 % |
| **near-field** (< 0.15 m) | 61.6 % | **61.6 %** | **61.6 %** | **61.6 %** | 88.0 % |

**Near-field structure is a constant 61.6 % across the interquartile range** — posture-independent,
therefore rigidly attached to the camera. `min structure depth = 0.011 m`: it sits 11 mm from the
lens. **500 of 500 frames are more than 50 % structure**; 60 are more than 90 %.

The consequence is visible in the surviving data: all 86 CLEAR frames sit at bearing
**21.00°–50.67°, median 29.49°, and not one below 15°**. The housing blocks the image centre, so
the target is only ever seen off-axis. That is also exactly why test 1b could not be evaluated.

### 4.3 What that means — and it is not "the robot is in the way"

A real ZED does not see 62 % of its own shell. **The URDF places the optical frame *inside* the
housing solid**, so `--housing visible` is not the realistic camera view; it is a modelling
artefact of the mount chain. P2's `hide_zed_housing` was therefore right, and for a better reason
than the one recorded — the contract explains it as "it occludes 44.7 % of the frame", i.e. as
sampling economy, when it is in fact a geometry error.

**Housing A/B census, same 500 poses:**

| housing | finite depth | target | occluder | structure | near-field | min struct z |
|---|---|---|---|---|---|---|
| **visible** | 74.88 % | 0.047 % | 0.185 % | **74.65 %** | **62.91 %** | 0.011 m |
| **hidden** | 41.51 % | 0.159 % | 0.619 % | **40.73 %** | **9.74 %** | 0.030 m |
| *analytic P3 set* | *0.697 %* | 0.159 % | 0.538 % | ***0.00 %*** | *0.00 %* | — |
| *P2's saved figures* | — | — | — | *6.4 %* | — | — |

With the housing hidden, 40.7 % structure and **9.74 % near-field** remain. That residual is
genuine self-geometry — the arm's own links and the ground plane, seen because random envelope
postures really do point the camera at them. It is 1.5× P2's 6.4 %, and P2 measured a single
favourable posture. **That ~10 % is the honest figure for what the real camera sees and what P4
should train on.**

## 5. A P3 conclusion that the real renderer overturns

Depth-reduction methods, same frames, method swapped:

| strategy | analytic P3 (med / p95) | **Isaac run 1 (med / p95)** | Isaac med \|range\| |
|---|---|---|---|
| `core_median` (the adopted default) | **1.603 / 3.640** | 1.808 / 4.011 | 1.193 mm |
| `centre_pixel` | 1.689 / 4.665 | 1.967 / 4.661 | 1.327 mm |
| **`core_percentile` (10th)** | 1.748 / 3.873 — *worse than median* | **1.480 / 3.049 — best on both** | **0.598 mm** |
| `full_mask_median` (P2's estimator) | 2.839 / 3.947 | 3.352 / 4.717 | 3.034 mm |

**The 10th percentile over the small core loses on the analytic renderer and wins on the real
one** — 18 % better median, 24 % better p95, and **2.0× better on range** than the adopted
`core_median`. The mechanism is clear and was predictable in hindsight: a real render has
partial-coverage edge pixels that blend target and background and therefore read *farther*. A low
percentile rejects them; a median does not. The analytic renderer has hard edges and no such
pixels, so the percentile had nothing to reject and only lost samples.

**Not yet a recommendation to switch.** It is measured on 86 frames that are biased off-axis
(§4.2), and O6 — behaviour under *real* ZED depth noise, where a low percentile is the fragile
choice — is still unmeasured. But `core_percentile` should be re-measured on the first
uncontaminated run, and the P3 default is now on notice rather than settled.

## 6. What is still not established

* **`footprint_ratio` is uninformative in this run** (median 0.000) — it is the rendered
  unoccluded footprint over the analytic one, and the numerator is zero in most frames because of
  §4.1. It will only mean something on a run where the target is actually visible.
* **Test 1b is open** (§3).
* **Unchanged from the audit, and deliberately out of scope here:** O3 (the physical target),
  O1 (`τ_lo`/`τ_hi`, still unmeasured), O6 (reduction radius under real depth noise), the target
  distribution (still `p_cam`-sampled, so the 0/500-in-command-box finding stands), and the
  colour shortcut (still one red target, one green occluder, no semantic mask stored).
* **The posture screen makes the posture distribution non-uniform over the 0.9 envelope** — a
  deviation introduced here to stop floor-pointing postures from losing whole episodes. It does
  not touch the label, the intrinsics or the sampling of `p_cam`.

---

## 7. Run 2 — housing hidden. The replication succeeds, and the last contract test closes.

Same script, same seed, same 500 poses, one flag changed.

| | run 1 — housing VISIBLE | **run 2 — housing HIDDEN** | wanted |
|---|---|---|---|
| CLEAR | 0.172 (86) | **0.602 (301)** | 0.60 ± 0.07 |
| PARTIAL | 0.044 (22) | **0.134 (67)** | 0.15 ± 0.07 |
| HIDDEN | 0.784 (392) | **0.264 (132)** | 0.25 ± 0.07 |
| detected | 108/500 | **369/500** (301/301 of CLEAR) | — |

**All three regimes land inside the pre-registered ±7 pp tolerance.** One flag moved the CLEAR
count from 86 to 301, which is the cleanest possible confirmation that §4's collapse was the
housing and not the sampling, the label chain, or the occluder planner.

### 7.1 Gates — all PASS on n = 301

| # | gate | run 2 | bar | |
|---|---|---|---|---|
| G1 | 3-D p95 | 4.400 mm | ≤ 6.690 | PASS |
| G2 | 3-D median | **1.855 mm** | ≤ 4.739 | PASS |
| G3 | bearing p95 | 0.2782° | ≤ 0.3721 | PASS |
| G4 | range p95 | 3.857 mm | ≤ 6.444 | PASS |
| G5 | mean du / dv | **−0.0284 / −0.0092 px** | \|·\| ≤ 0.15 | PASS |
| G6 | worst `cam_pose_residual_mm` | 0.744 mm | ≤ 1.000 | PASS |

`du`/`dv` improved 2.6×/4.3× over run 1 and now sit within 0.02 px of P2's fixed-harness
+0.0093/+0.0080 — the off-axis bias run 1's clipped view imposed is gone.

### 7.2 CONTRACT TEST 1b — evaluated, and it PASSES decisively

The test run 1 could not form, because it needs CLEAR frames in both bearing bands:

```
z_meas/z_analytic   bearing<15d  1.0035 (n=88)    bearing>35d  1.0003 (n=89)
trend -0.0032       ray-length would give about +0.414       PASS (flat)
```

Measured drift **−0.0032** against a **0.05** bar, where `distance_to_camera` would have produced
**+0.414**. The depth annotator is `distance_to_image_plane`, confirmed by a two-band trend rather
than by trusting the config string. **All four renderer-side contract tests (1, 3, 4, 5) are now
closed.**

### 7.3 The other two predictions

* **Prediction 2 held again**, on the full sample: `full_mask_median` range median **3.074 mm** vs
  P2's 2.760 mm, **ratio 1.114**; bearing ratio **1.065**. Both inside ±25 %, and closer than the
  analytic run's 0.85. Step 8 is closed on 301 frames.
* **Prediction 3 held:** `footprint_ratio` median **0.956** — below 1 as predicted, now that the
  numerator is non-zero. Shading and the colour threshold trim ~4 % of the analytic footprint.

### 7.4 The depth-reduction reversal is confirmed, not a small-sample artefact

| strategy | analytic P3 | Isaac run 1 (n=86) | **Isaac run 2 (n=301)** | run 2 med \|range\| |
|---|---|---|---|---|
| `core_median` (adopted default) | **1.603 / 3.640** | 1.808 / 4.011 | 1.855 / 4.400 | 1.341 mm |
| `centre_pixel` | 1.689 / 4.665 | 1.967 / 4.661 | 1.802 / 4.407 | 1.134 mm |
| **`core_percentile` (10th)** | 1.748 / 3.873 *(worst but one)* | **1.480 / 3.049** | **1.494 / 3.278** | **0.760 mm** |
| `full_mask_median` | 2.839 / 3.947 | 3.352 / 4.717 | 3.432 / 4.732 | 3.074 mm |

On 301 rendered frames the 10th percentile beats the adopted median by **19 % on 3-D median,
25 % on p95, and 1.8× on range**. It lost on the analytic renderer and wins on both real ones.
Mechanism: a real render has partial-coverage edge pixels that blend target and background and
therefore read *farther*; a low percentile rejects them, a median does not. The analytic renderer
has hard edges and no such pixels, so the percentile had nothing to reject and only lost samples.

**Still not a switch, for one specific reason:** O6. A low percentile is the *fragile* choice
under real ZED depth noise, which is exactly the regime nobody has measured. But `core_median` is
no longer the evidenced default — it is the default that beat a renderer without flying pixels.

## 8. FROZEN / PROVISIONAL / OPEN — the delta from the audit

| item | was | now |
|---|---|---|
| 154×112 and its intrinsics | FROZEN | **FROZEN**, and now verified against the live camera (`max\|ΔK\| = 0`) |
| `point_cam*` authoritative, pixel convention, visibility/regime mechanism | FROZEN | **FROZEN**, and now validated on the real renderer |
| **renderer choice for the main set** | **OPEN** | **RESOLVED — Isaac, validated.** Contract tests 1, 3, 4, 5 closed; three independent paths agree to ≤ 11 % |
| **visible wrist / camera housing** | **OPEN** | **RESOLVED with a caveat — hide the housing, keep the rest of the robot.** Not a sampling convenience: the URDF puts the optical frame *inside* the housing solid, so "visible" is a modelling artefact, not the real camera view. Frames now carry **9.74 % near-field self-geometry**, which is genuine and 1.5× P2's single-posture 6.4 % |
| `max(0.20 × r_mask, 1.0 px)` core radius, `core_median` | PROVISIONAL | **PROVISIONAL and now contested** — §7.4. Re-decide with O6 |
| **NEW: the URDF housing/optical-frame geometry** | — | **OPEN.** Hiding a prim is a workaround. The lens belongs on the housing's front face, not inside the solid. Until fixed, every rendered dataset depends on a `MakeInvisible` call, and any *real* housing vignetting is unmodelled |
| target / search distribution | OPEN | **OPEN, unchanged.** Still `p_cam`-sampled; 0/500-in-command-box stands. Contract §8's three sources at main-generation time |
| O3 physical target · O1 `τ_lo`/`τ_hi` · O6 · colour shortcut · confidence | OPEN | **OPEN, unchanged.** None was in scope |

**Three axes, re-scored:**

| axis | audit verdict | **now** |
|---|---|---|
| A. renderer realism | GOOD FOR P3 VALIDATION only | **GOOD ENOUGH FOR P4** |
| B. robot / camera visual context | NEEDS P4 WORK | **GOOD ENOUGH FOR P4** (housing hidden), one URDF defect filed |
| C. target / search distribution | NEEDS P4 WORK | **NEEDS P4 WORK** — untouched by design |

## 9. Recommendation

**The renderer-side blocker is cleared.** The minimum step the audit defined is complete: the
label generator produces correct labels through the real Isaac path, at the adopted resolution,
in a real scene, with the housing decision made on evidence rather than inherited.

**P4 may proceed to main dataset generation**, subject to the two things that were never this
step's to settle:

1. **O3 — the physical target.** Still owed, still blocking the main set, unchanged by this run.
2. **The distribution.** Generate from contract §8's three sources (frozen-v3 teacher rollouts
   40 %, scripted sweeps 30 %, randomised 30 %) rather than the `p_cam` sampling used here, which
   exists to exercise geometry and is off-distribution for placement by construction.

Two decisions worth taking at the same time, both cheap and both now evidenced:

* **`core_percentile` vs `core_median`** (§7.4) — a 19–25 % accuracy difference on the metric P4
  is judged by, currently defaulted the wrong way on analytic-renderer evidence.
* **Fix the URDF housing geometry** rather than depending on `hide_zed_housing` forever.

**Do not read run 1 as a failed run.** It is the measurement that made the housing decision
possible, it is the only run in which the G6 tripwire has ever fired on a real defect, and its
collapse is the reason we know the analytic set could not have caught any of this.
