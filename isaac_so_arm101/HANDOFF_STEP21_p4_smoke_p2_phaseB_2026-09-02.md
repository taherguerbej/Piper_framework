# STEP 21 — P4 smoke part 2: D1c recorded, head (b) PASSES Phase A-redo at 0.923 mm, and the seed-averaged Phase B

**Read this line first:** under D1a+D1b+D1c head (b) **passes** Phase A-redo at **0.923 mm**
(bar 2 mm; predicted 1.678). Phase B ran as pinned — both heads × 3 runs, 6,000 steps,
val-selected checkpoints — and the numbers are in §4. **No recommendation is made here**;
the pre-registered rule is yours. The line-368 unit test is in the suite (20 pass, 3 strict
xfail) and it surfaced one more property of the adopted reduction, recorded in §3 with its
one-axis controls. Wall-clock ≈ 37 min. Nothing committed.

---

## 1. THE D1 BLOCK — echoed verbatim, now with D1c

```
DEVIATION D1, recorded here and to be echoed in the handoff verbatim:
  D1a — §4.3's depth route is changed from a single bilinear tap to the adopted
  core_percentile reduction, reconciling §4.3 with the P2/P3 depth-reduction
  contract; motivated by STEP17 §2 (route floor 4.097 mm with PERFECT GT keypoints
  vs 1.087 mm core_percentile on the same 64 frames).
  D1b — the keypoint logit map is mapped through the ACTUAL scale (H/h, W/w),
  never a hardcoded x4 (STEP17 §3A; the /16-vs-/14 lesson from STEP7).
  The head's architecture — spatial softmax, keypoint expectation, range offset —
  is UNCHANGED.
  NOT changed: §4.4's term weights. Pre-registered: at the plateau L_heat is
  ~97.5% of head (b)'s loss, so a weak head-(b) Phase B may reflect term scaling,
  not the design — report, do not fix here.

DEVIATION D1c, appended to the D1 block and echoed verbatim:
  D1c — §4.3's range offset is applied ALONG THE RAY (§4.3 prose, line 368;
  recover_point_cam), not added to z (§4.3 formula). The formula contradicts the
  prose and cannot pass line 368's own <1 mm synthetic-sphere test above ~16deg
  bearing; STEP20 §2 measures the discrepancy at r(1/cos(theta)-1) = 3.0 mm
  median on the Phase A frames. STEP17 §2's "3.8x reduction" attribution is
  retracted per STEP20 — the reduction is worth 2.1x on top of the offset fix
  (1.9x alone), the offset 3.6x.
  D1a, D1b unchanged. §4.4 weights still NOT changed; L_heat-dominance caveat
  (96% at step 1999, STEP20 §3) still pre-registered.
```

Standing-rule addition (this task): **any control must differ from the treatment on
exactly ONE axis — a multi-axis control is not a control.** Applied in §3.

Pre-registered before Phase B (STEP19 §6, in the script's docstring): head (b)'s loss on
the 485 weighted PARTIAL frames is noisy *by design* (mask-free 1 px disk under a near
occluder returns the occluder's depth; nothing learnable on the route can correct it);
stored depth is float16 (half-spacing 0.12 / 0.24 / 0.49 mm below 0.5 / 0.5–1 / 1–2 m).

**Where D1c lives:** `geometry.centre_from_surface_depth(uv, z_surface, K, r, offset="ray")`
is the ONE canonical implementation; the training head's torch step is asserted equal to
it (float64, atol 1e-12, both conventions) alongside the two standing asserts. The control
phase reproduces STEP20's 3×2 table bit-for-bit through the new function.

---

## 2. PHASE A-REDO — head (b), D1a+D1b+D1c: PASS

Protocol identical to STEP20 §3 (64 CLEAR train frames, 2000 steps, LR 3e-4, batch 32,
seed 20260901, best-in-budget, both numbers). `p3_results/p4_smoke_p2/20260902_113338_phasea/`.

| | value |
|---|---|
| best-in-budget train 3-D median | **0.923 mm** |
| final step (1999) | 0.923 mm (p95 3.47) |
| verdict | **PASS** (bar 2 mm; prediction was 1.678) |
| keypoint error at the end | \|du\|+\|dv\| median 0.157 px, p95 0.474 |
| depth-route fraction | 0.984 (1 of 64 fell to `z_learned`) |
| params / ms per step | 406,861 / 52.3 |

| step | loss | train med mm | L_kp | L_heat | heat share |
|---|---|---|---|---|---|
| 0 | 0.3187 | 320.8 | 2.4e-1 | 0.674 | 21 % |
| 400 | 0.0787 | 12.17 | 1.5e-2 | 0.631 | 80 % |
| 800 | 0.0619 | 3.14 | 5.4e-3 | 0.563 | 91 % |
| 1200 | 0.0491 | 1.15 | 1.7e-3 | 0.474 | 96 % |
| 1600 | 0.0397 | 1.45 | 1.1e-3 | 0.386 | 97 % |
| 1999 | 0.0324 | 0.92 | 5.6e-4 | 0.318 | **98 %** |

Same seed, same batches, same init as STEP20's 3.110 mm run: the only change is the
offset convention — a one-axis comparison, 3.110 → 0.923 mm.

---

## 3. THE LINE-368 UNIT TEST — in the suite, and what it found

`src/isaac_so_arm101/perception/tests/test_geometric_route.py`: analytic sphere
(`synthetic.render_sphere_view`) at the adopted 224×126 / 52.64°, GT (u, v) = projection
of the centre, the head's route (1 px-disk reduction → `centre_from_surface_depth`).
**Gate:** bearing 0–45° in 5° steps at Z = 0.5 m, < 1 mm. **Result: 20 passed, 3 xfailed
(strict).**

| test | axis varied | result |
|---|---|---|
| ray offset, `core_percentile` (the adopted route) | — | **passes 0–30°; FAILS 35/40/45° at 1.59 / 1.18 / 1.57 mm** → recorded as strict xfail |
| ray offset, `core_median` | reduction only | **passes all bearings, max 0.34 mm** |
| z offset, `core_percentile` | offset only | fails everywhere above 16°, as predicted (negative control; agrees with ray on axis) |
| `z_s + r cosθ` == `p_s + r p̂_s` | — | identical to 1e-12 (200 draws) |

**The finding, pinned to the reduction by the one-axis controls:** a *low percentile* over
a disk on an *obliquely viewed* sphere picks the near flank — a first-order bias
≈ pixel_size × sinθ (4.1 mm/px at 45°, 0.5 m) that a median cancels. It is a property of
D1a's percentile, not of D1c's geometry, which the median control verifies independently.

**And it does not transfer to the real renderer — the one-axis control on the 64 real Phase
A frames, ray offset, GT keypoints:**

| reduction (1 px disk) | median | p95 | bearing ≥ 35° (n = 15) | < 35° |
|---|---|---|---|---|
| **`core_percentile`** (D1a) | **0.524** | **1.690** | 0.809 | 0.443 |
| `core_median` | 0.911 | 2.076 | 0.908 | 0.913 |
| `centre_pixel` | 0.841 | 2.690 | 0.874 | 0.785 |

On Isaac's render the percentile still wins — `depth_reduce`'s documented analytic-vs-real
split, now seen inside a 1 px disk. **D1a stands.** The xfail is *strict* so a silent change
to the reduction flips the suite. O6 (real ZED noise) remains where this could move.

Range sweep (report, not gate; ray offset, median / max mm over 0–45°):

| Z | `core_percentile` | `core_median` |
|---|---|---|
| 0.30 m | 0.326 / 0.972 | 0.082 / 0.172 |
| 0.50 m | 0.485 / 1.587 | 0.121 / 0.341 |
| 0.75 m | 0.678 / 2.301 | 0.272 / 0.731 |
| 1.00 m | 0.973 / 2.959 | 0.512 / 1.340 |

**Correction of my own STEP19 §6 estimate:** I sized the 1 px-disk floor as sphere sagitta
(second-order, 0.34 mm at 0.5 m). The actual high-bearing floor is the first-order
near-flank term above — 1.57 mm at 45°/0.5 m. The recommendation to pin the gate's range
was right; the reason given was incomplete.

---

## 4. PHASE B — both heads × 3 runs, val-selected

Pinned: LR 3e-4 constant, no schedule/warmup/augmentation, 6,000 steps, batch 32, seeds
20260901 / 20260902 / 20260903 (same three for both heads, NOT matched pairs — cuDNN
nondeterminism, STEP17 §5), train = 2,640 position-loss frames (HIDDEN excluded from both),
val (240 CLEAR) every 250 steps, checkpoint = best val median, test/OOD at that step only.
Head (b) under D1a+D1b+D1c. `p3_results/p4_smoke_p2/20260902_121125_phasereport/report.md`.

| head | seed | sel. step | val med/p95 | **test med/p95** | **ood med/p95** | ood/test | val med, last 4 evals |
|---|---|---|---|---|---|---|---|
| a | 20260901 | 5750 | 25.28 / 115.4 | 22.75 / 90.5 | 24.64 / 91.6 | 1.08 | 31.97 > 26.88 > 25.28 > 25.98 |
| a | 20260902 | 6000 **(binding)** | 28.79 / 127.2 | 21.82 / 87.0 | 25.29 / 111.6 | 1.16 | 30.13 > 32.49 > 30.85 > 28.79 |
| a | 20260903 | 6000 **(binding)** | 27.01 / 141.6 | 23.34 / 110.3 | 27.22 / 114.3 | 1.17 | 29.15 > 40.09 > 32.25 > 27.01 |
| b | 20260901 | 6000 **(binding)** | 1.83 / 5.32 | 1.55 / 5.47 | 1.76 / 5.93 | 1.13 | 1.89 > 1.97 > 2.01 > 1.83 |
| b | 20260902 | 2250 | 1.76 / 5.63 | 1.61 / 5.69 | 1.89 / 5.41 | 1.17 | 1.77 > 1.83 > 2.12 > 1.86 |
| b | 20260903 | 5750 | 1.98 / 8.02 | 1.84 / 6.24 | 2.01 / 6.41 | 1.09 | 2.05 > 2.49 > 1.98 > 2.34 |

mm; val is the selection criterion and therefore optimistic; test/OOD are clean. Params
406,851 (a) / 406,861 (b); 47–52 ms/step, ~5.0–5.5 min per run.

**Across-run spread** (min / mean / max):

| head | test median | test p95 | OOD median | OOD p95 |
|---|---|---|---|---|
| a | 21.82 / 22.64 / 23.34 | 87.0 / 95.9 / 110.3 | 24.64 / 25.72 / 27.22 | 91.6 / 105.8 / 114.3 |
| b | 1.55 / 1.67 / 1.84 | 5.47 / 5.80 / 6.24 | 1.76 / 1.89 / 2.01 | 5.41 / 5.92 / 6.41 |

**Non-overlapping-range check** (report only): head (b) below head (a) outside the spread
on test and OOD, median and p95 — all four **True**; the reverse all False. Ratio of means
≈ 13.6× (test median), 13.6× (OOD median).

**Budget:** head (a) is still descending at 6,000 steps in all three runs (two binding, the
third selected at 5750 with the val curve still falling); head (b) plateaus by ~2,000
steps (val 1.8–2.0 mm from step 1750 on; seed 2 selected at 2250). Reported, not extended.

**Baselines** (CLEAR frames per split, med / p95 mm):

| split | (i) train-mean XYZ | (ii) axis @ train-median range (0.52 m) | (iii) `baseline_estimate` |
|---|---|---|---|
| val | 279.2 / 743.0 | 280.8 / 734.5 | 1.108 / 2.112 |
| test | 265.4 / 773.1 | 274.1 / 758.3 | 1.100 / 2.105 |
| ood | 269.2 / 753.4 | 274.9 / 750.9 | 1.063 / 2.152 |

Pre-registered readings, checked against the table: both heads beat (i) and (ii) on every
split; the non-learned (iii) leads both learned heads — by ~1.5× over head (b) and ~20×
over head (a) — as expected at 2.6 k frames; the geometric prior leads head (a), direction
as pre-registered, size 13.6×.

**OOD ratio vs the §4.6 > 2× trigger** (328 vs 281 CLEAR frames, coarse): head (a)
1.08 / 1.16 / 1.17, head (b) 1.13 / 1.17 / 1.09. None near 2×. Note (iii) gives 0.97 —
viewpoint-blind by construction.

---

## 5. SPOT-CHECK — test split, best run per head by val median

`p3_results/p4_smoke_p2/20260902_121128_phasespotcheck/spotcheck/` — GT white `+`, head (a)
black, head (b) gold, 6× upscale. Best runs: (a) seed 20260901, (b) seed 20260902.

| frame | vf | head (a) | head (b) |
|---|---|---|---|
| CLEAR 0200 | 1.00 | 17.76 | 0.83 |
| CLEAR 0201 | 1.00 | 29.79 | 1.81 |
| CLEAR 0202 | 1.00 | 11.12 | 1.82 |
| CLEAR 0203 | 1.00 | 22.09 | 3.80 |
| PARTIAL 0212 | 0.12 | 56.0 | **223.0** |
| PARTIAL 0217 | 0.60 | 58.5 | **175.9** |
| PARTIAL 0565 | 0.66 | 19.8 | 5.5 |
| PARTIAL 0568 | 0.20 | 193.1 | 218.5 |

mm. On CLEAR frames both heads land on the blob; head (a) sits 2–5 px off (≈ 6.1 mm/px).
On PARTIAL 0212 (viewed) the gold keypoint is *on the target's visible rim next to GT* while
the error is 223 mm: the green occluder covers the centroid, the 1 px disk reads the
occluder's depth, and the route has nothing learnable to correct it — **the pre-registered
mechanism, seen**. Head (a) on the same frame puts its keypoint on the occluder's centre.
PARTIAL is a training regime here (weighted), never an eval one; these are shown, not scored.

---

## 6. STANDING RULES, ARTEFACTS, WALL-CLOCK

Own directory per launch (12 launches this step, none shared); three equivalence asserts
on and passing every launch; `__main__` guard verified; npz materialised once; gitignore
rules from STEP20 in force. One implementation slip: a nested same-quote f-string
(a py < 3.12 `SyntaxError`) in the report phase — caught by the launch, fixed, no result
affected.

* `scripts/vision/p4_smoke_p2.py` — D1c, `centre_z_t` + `check_centre_route`, `--offset ray`
  default, val-trend column
* `src/isaac_so_arm101/perception/geometry.py` — `centre_from_surface_depth`
* `src/isaac_so_arm101/perception/tests/test_geometric_route.py` — new, 23 tests
* `p3_results/p4_smoke_p2/20260902_113336_phasecontrol/` — the 3×2 table via the canonical function
* `p3_results/p4_smoke_p2/20260902_113338_phasea/` — Phase A-redo (ray)
* `p3_results/p4_smoke_p2/20260902_11{3743,4411,5017,5529}_phaseb_*`, `20260902_120{044,554}_phaseb_*` — six runs, each with `config.json`, `result.json`, selected `.pt`
* `p3_results/p4_smoke_p2/20260902_121125_phasereport/{report.md,summary.json}`
* `p3_results/p4_smoke_p2/20260902_121128_phasespotcheck/{spotcheck.json,spotcheck/*.png}`

Wall-clock: training 34.6 min (Phase A-redo 1.8 + six Phase B runs 5.0–5.5 each), report
and spot-check ~1 s each, tests 0.6 s — **≈ 37 min** against the ~35 estimated.
**Nothing committed.**
