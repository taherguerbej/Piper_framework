# Track A — implement the six validated P4-prep items

Everything below was empirically tested in `P4_VALIDATION_RESULTS_2026-08-31.md`.
**Do not re-litigate the decisions — only implement them.** Cite the relevant test
number in a comment or docstring at each site you touch.

Run everything with `env -u PYTHONPATH .venv/bin/python` (ROS on `PYTHONPATH` breaks
pytest); use `python -u` for anything that launches Isaac.

---

## 1. Resolution: 98×70 → 154×112

`src/isaac_so_arm101/training/dual_piper_vision_env_cfg.py:88-89`

```
CAMERA_WIDTH: int = 98    ->  154
CAMERA_HEIGHT: int = 70   ->  112
```

Test 1: the instantiated config trees for `DualPiperV5SEnvCfg` (764 leaves) and
`DualPiperV5REnvCfg` (852 leaves) diff to **zero** differing paths, so `model_399`
and its determinism cannot be affected. `DualPiperVisionEnvCfg` diffs to exactly the
two intended paths and nothing else. Live-camera `K` then agrees with
`labels.default_intrinsics()` to **8.51e-07** (0.223 of one float32 ULP) instead of
disagreeing by **28.0** — which is 560× over `p3_isaac_replication.py:485`'s own
`dK > 0.05 → ABORT` gate. This is a live defect, not a tidy-up.

`focal_length` must remain **solved** from the half-FOV, never hand-set. Confirm it
still equals `_focal_length_for_half_fov(55.0, aperture)` = 7.336424481592235.

---

## 2. Image-resize convention — **scale-to-width, then PAD**

### The correction, and why it matters

`P4_VALIDATION_RESULTS §2.3` labels its recommended case "crop to 11:8 then scale".
**That label is wrong and the arithmetic under it is right.** `p4_validation/test2_fov.py:68`
computes `resized(154/480, 154/480)` — a *uniform scale by width*, not a crop. The two
are different operations with opposite outcomes:

| operation | fx_eff | fy_eff | fy ratio | vertical err @0.5 m, 5→45 px |
|---|---|---|---|---|
| naive stretch (sx=154/480, sy=112/270) | 58.79 | 76.01 | 1.410 | 13.5 → 121.3 mm |
| **crop 480→371 to 11:8, then scale** | 76.01 | 76.01 | 1.410 | **13.5 → 121.3 mm** |
| **scale by width (sx=sy=154/480), then pad** | 58.79 | 58.79 | 1.090 | **3.8 → 34.6 mm** |
| uniform scale to `f_sim`, then pad | 53.92 | 53.92 | 1.000 | 0.0 |

Cropping 16:9 → 11:8 removes **width** (480→371). It cannot change the vertical
mapping, so it reproduces the stretch error exactly. The 3.8–34.6 mm column comes from
scaling 480→154 uniformly, which yields **154×87** and requires **25 rows of padding**
to reach 112.

There is never anything to crop: the real ZED is narrower than the sim on **both** axes
(52.64° vs 55.00° horizontal, 36.38° vs 46.09° vertical).

### What to do

**No code site exists.** `grep` over `src/` and `scripts/` finds no resize of a
real/rendered frame to 154×112 — the only `Image.resize` calls are `NEAREST` diagnostic
upscalers in `diag_marker_render.py` and `diag_hide_zed_body.py`. The deployment resize
path is P6. **Do not invent a call site.**

Deliverable: write the convention down as a docstring block in
`src/isaac_so_arm101/perception/labels.py`, beside `IMAGE_WIDTH/IMAGE_HEIGHT` and
`default_intrinsics()` (`labels.py:66-85`). State: the operation (uniform scale to
width 154, then symmetric zero-pad to 112 rows), the numbers in the table above, that
crop is the wrong operation and why, and that the residual fy ratio of 1.090 is *not*
zero — exact agreement with `K_sim` needs 141×79 content in a 154×112 canvas.

**Put it in `labels.py`, not `dual_piper_v5s_obs.py`** — see the carve-out at the end.

---

## 3. `radius_m` into the label schema

Test 0: regeneration is ~2.5 h end-to-end (dominated by settling, not rendering), so
this is **not** cost-driven — the "extension is a data change not a contract change"
argument is not load-bearing. Add it because it is nearly free and obviously right
while the schema is already being touched.

Real symbol names (the plan's "occluder planner" and "footprint_ratio" do not exist):

* `TargetLabel` — `src/isaac_so_arm101/perception/labels.py:200-217`. Add `radius_m: float`.
* `make_label(...)` — `labels.py:251+`. Thread it through.
* The visibility fields are `visible_fraction` and `n_footprint_px`
  (`src/isaac_so_arm101/perception/synthetic.py:250-252`), not `footprint_ratio`.
* The occluder placer is `_occluder_for(rng, p_cam, want_partial, K)` —
  `scripts/vision/p3_generate_smoke_dataset.py:157`.

While here, collapse the existing triplication rather than adding a fourth copy:
`RADIUS_M = 0.025` is defined at `p3_generate_smoke_dataset.py:59` (with the comment
`# == dual_piper_vision_env_cfg.TARGET_MARKER_RADIUS`), `tests/test_labels.py:48` and
`tests/test_depth_reduce.py:21`. `test_labels.py:82` already asserts agreement with
`TARGET_MARKER_RADIUS`; keep that tripwire working.

---

## 4. Main set at 5 cm only — **record the decision, do not generate**

Test 4: the size↔resolution equivalence §4.1 leaned on is **false** (p ≤ 0.0014 — the
low-resolution arm is worse by 1.63 mm @0.5 m and 1.07 mm @0.3 m at matched footprint).
The standalone size penalty is also weaker than §4.1 projected: measured paired Δ total
is **+0.05 mm, CI [−0.39, +0.56], p = 0.86 — not detected**, against a predicted +0.89 mm.
5 cm-only remains the right call, now for the correct reason (§2's "commit to (c) or
stay clean on (a)" argument, which Test 4 leaves untouched).

Record this in `P3_DATASET_CONTRACT_2026-08-30.md` §13 with the measured numbers, and
add a warning that **§4.1's table must not be used to size an error budget** — its 5 cm
total (2.00 vs measured 2.04 mm) is right only by cancellation of two offsetting term
errors (bearing over-predicted 1.89 vs 1.21, range under-predicted 0.64 vs 1.42), and
its "counterintuitive" inverted-range result is not reproduced by the renderer
(+0.02 mm, p = 0.585).

## 5. Held-out 3/4/6 cm eval set — **record the plan, do not generate**

Contract item 7.4. Test 0 makes it near-free; Test 4 raises its value, because the size
penalty is now an open *measured* question rather than a settled analytic one. Write the
spec into the contract beside §13.

## 6. `core_percentile` vs `core_median` — leave the default alone

Test 3, two independent proofs: transitive import closure of `labels.py` is
`{geometry, labels}`, and the reachable call graph from `make_label` is 8 functions
across those 2 modules — `depth_reduce` and `baseline_estimate` are unreachable even at
import time. Reverse control confirms the scan can find a real edge
(`baseline_estimate → depth_reduce` is True). Label generation has **zero** dependency
on the reduction method. Deferring to O6 is safe. Change nothing; note the proof in
`depth_reduce.py`'s docstring so the question is not reopened.

---

## Verification, after item 1

1. Full offline suite, both trees, comparing **per-test outcome identities**, not totals:
   319 outcomes, 319 passed, `diff` empty. `perception/live_detect_test.py` fails at
   collection with `ModuleNotFoundError: rclpy` in *both* trees (ROS is not in the venv)
   — exclude it with `--ignore`, it is a pre-existing failure unrelated to resolution.
   A `src`-only copy is **not** a valid harness: `test_labels.py:30-34` resolves
   `_REPO = parents[3]` and reads `scripts/analysis/p05_resolution_sweep.py`, and
   `test_noise_check.py:108` self-skips on a missing `logs/rsl_rl/<run>`.
2. The config-tree diff from Test 1, via `p4_validation/p4t1_cfg_dump.py`, confirming
   `DualPiperV5SEnvCfg` and `DualPiperV5REnvCfg` are still **empty** and
   `DualPiperVisionEnvCfg` differs at exactly `scene.wrist_cam.{width,height}`.
3. `test_p05_resolution_geometry.py` + `test_labels.py`: 56 passed.

Report: suite status, the config-tree diff confirmation, and the files touched. **STOP.**

---

## Explicitly out of scope

**Do NOT touch the FOV constants.** `HALF_FOV_DEG = 55.0` is duplicated at **seven**
sites — `labels.py:74`, `dual_piper_v5s_obs.py:71`, `p05_resolution_sweep.py:210`,
`test_p05_resolution_geometry.py:43`, `live_camera_view.py:184`,
`static_camera_check.py:103`, `diagnose_camera_render.py:72` — plus a string-literal
pin at `test_p05_resolution_geometry.py:175` and an import-time tie in
`test_labels.py:70-71`. `ZED_HALF_FOV_V_DEG = 37.3` has one site,
`dual_piper_v5s_obs.py:94`. Both are Track B.

**Do NOT touch `v5-S`'s obs code, `v5-R`, any checkpoint, or run any training.**

**Do NOT generate the main dataset.** It is not one command away and it is not this task:

* No main-set generator exists. `scripts/vision/` has only
  `p3_generate_smoke_dataset.py` (synthetic, `--frames 500` default),
  `p3_isaac_replication.py`, `p4_size_resolution_test.py` and diagnostics. There is no
  record writer, manifest, or split-assignment module — contract §14 step 6 is unbuilt.
* Contract §14 mandates a ramp first: step 7 (5 000-frame smoke set), step 8 (compare
  its non-learned floor against P2's 154×112 numbers — "the check that the generator
  and the sweep agree"), then step 9's 20 k → 50 k scaling check. §14 says outright it
  is far cheaper to find a disagreement at 5 000 frames than at 150 000.
* Track B may change the training camera's **aspect ratio** (sim 1.375 vs the ZED's
  1.778), which would invalidate every generated frame. Generating first is the same
  "buried under a change nobody checked for" risk Track B exists to avoid, inverted.
