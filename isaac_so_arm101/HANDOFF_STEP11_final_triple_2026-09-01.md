# STEP 11 — the final triple applied: 52.640 deg camera, 224x126, `core_percentile`

**Read this line first:** the three decisions of Steps 7-10 are now **in the source**, applied
together in one re-verification pass, and the P3 + Isaac replication was re-run on top of them.
**All eight pre-registered gates PASS, better than every previous run on five of six.** The
`HALF_FOV_DEG` name was split so the camera's optical field could move to 52.640 deg **without
touching the reward cone `model_399` was trained against** — and that is proved, not asserted:
the fully instantiated `v5-S` and `v5-R` config trees diff to **ZERO** substantive paths.

**Scope:** one combined change + one combined verification. No v5-S gate check (that is the
next task). No roll screen (left OFF). Nothing committed.

---

## 1. THE NAME SPLIT

`HALF_FOV_DEG` carried two different quantities. They are now two constants.

| | name | value | definition site | referenced by |
|---|---|---|---|---|
| **CAMERA — an optical field, `atan((W/2)/fx)`** | `HALF_FOV_DEG` / `CAMERA_HALF_FOV_DEG` | **55.0 -> 52.640** | `perception/labels.py`, `p05_resolution_sweep.py`, `dual_piper_vision_env_cfg.py` | the dataset's `K`, the P0.5 measurement camera, the spawned training camera |
| **POLICY — a circular visibility cone** | `POINTING_CONE_HALF_FOV_DEG` | **55.0, UNCHANGED** | `training/mdp/dual_piper_teacher_obs.py` (one home) | `v5s_obs.py` (the headline gate), 4 reward params across `v5s`/`v5r`/`teacher` env cfgs, 2 `teacher_obs` defaults |

52.640 = `atan((480/2)/183.23)`, derived from the real ZED's published `camera_info`. See
`HANDOFF_STEP10` for why 183.23 is authoritative and why the "5.8% fx defect" is closed.

### The name matters, and a test caught it

The constant was first called `POINTING_CONE_HALF_DEG`. That **broke the contract's automatic
threshold inventory**, which matches names against `(...|fov|...)` — dropping "FOV" from the
name made the constant invisible to the scanner that exists to notice new thresholds. Renamed
to `POINTING_CONE_HALF_FOV_DEG` and the inventory sees it again. Worth remembering: in this
repo a constant's NAME is load-bearing, not just its value.

### The link that had to be cut, and what it costs

`dual_piper_vision_env_cfg.__post_init__` used to solve the camera's focal length **from the
reward**:

```python
half_fov_deg = self.rewards.left_camera_pointing.params["half_fov_deg"]
focal_length = _focal_length_for_half_fov(half_fov_deg, CAMERA_HORIZONTAL_APERTURE)
```

with the stated rationale that "the rendered field and the estimator's geometric `visible` flag
describe the same cone by construction". **That construction is now deliberately broken**, and
the consequence is written at the site rather than left to be discovered:

> the estimator's geometric `visible` flag now describes a cone **2.36 deg wider** than the
> rendered image's horizontal half-field, so a target between 52.640 and 55.0 deg off-axis
> reads "visible" while being off the frame.

**That gap already existed and was larger on the other axis.** The cone is circular and the
sensor is 16:9, so only ~75% of the cone's solid angle is inside the image
(`dual_piper_v5s_obs`, Monte Carlo 200k). Tying the two constants together never fixed the
shape mismatch — it only hid the horizontal component of it. Making the disagreement explicit
is the improvement here; closing it is a P0.6 labeller question, not a constant.

### Tests rewritten

| test | before | after |
|---|---|---|
| `test_labels.py::test_half_fov_agrees_with_the_policy_and_the_sweep` | pinned `labels` to `v5s_obs.HALF_FOV_DEG` — a POLICY constant | `test_camera_half_fov_agrees_across_the_three_camera_sites`: labels == sweep == vision cfg |
| — | — | **NEW** `test_camera_half_fov_is_derived_from_the_real_zed_intrinsics`: recomputes `atan((480/2)/183.23)`, so a future edit must survive its own derivation |
| — | — | **NEW** `test_pointing_cone_is_a_separate_constant_and_did_not_move`: fails loudly if the cone moves, if the two are re-merged, or if the old shared name returns |
| `test_resolution_is_the_p2_optimum` | `(154,112)` pinned to `RESOLUTIONS[1]` | `(224,126)` pinned to the vision cfg's `CAMERA_WIDTH/HEIGHT` + an exact-16:9 assertion. `RESOLUTIONS` is left as P2's **historical** candidate set — it is a measurement DESIGN whose aspect spread sets the sweep's narrowest-vertical placement bound, not a record of what is adopted |
| `test_stage0_contract.py` fov pin | `ast.literal_eval` -> `[55.0, 55.0]` | two-part: every site must **reference the one name**, AND that name's value must still be 55.0 |
| `test_p05_resolution_geometry.py` mirror | `HALF_FOV_DEG = 55.0`, implicitly "the current constant" | explicitly labelled **P2's frozen design**. It is NOT propagated to 52.640 on purpose: `p05_results/prereg_predicted_floor.csv` was frozen against it, and following the live value would silently re-baseline a pre-registration. Only `test_matches_sweep_script` tracks the live value |
| `test_depth_reduce.py` floor demo | `0.20*r_mask < 1.0` unconditionally | per-standoff regime — see §4 |

---

## 2. THE CONFIG-TREE DIFF — `v5-R` and `v5-S` provably untouched

Method, the same discipline as P4 TEST 1: reconstruct the **complete** pre-edit source tree
(all of today's edits reverted, not just the rename), instantiate `DualPiperV5SEnvCfg`,
`DualPiperV5REnvCfg` and `DualPiperVisionEnvCfg` in a separate process against each tree, flatten
both to leaves, diff. Filtering only two known per-process noise classes — `repr`s containing a
memory address (`<property object at 0x...>`, `_abc_impl`) and `scene.robot.spawn.asset_path`,
which differs because the reconstruction lives in a scratchpad:

| tree | leaves | raw diffs | **substantive diffs** |
|---|---|---|---|
| **`v5s`** | 679 | 27 | **ZERO** |
| **`v5r`** | 726 | 30 | **ZERO** |
| `vision` | 832 | 33 | **3, all intended** |

The three intended ones:

```
vision.scene.wrist_cam.width               154 -> 224
vision.scene.wrist_cam.height              112 -> 126
vision.scene.wrist_cam.spawn.focal_length  7.336424481592235 -> 7.999069350258725
```

And the cone's value read **out of the instantiated trees**, before -> after:

| path | before | after |
|---|---|---|
| `v5s.rewards.left_camera_pointing_cone.params.half_fov_deg` | 55.0 | **55.0** |
| `v5r.observations.estimate.estimated_target_position.params.half_fov_deg` | 55.0 | **55.0** |
| `vision.observations.policy.estimated_target_position.params.half_fov_deg` | 55.0 | **55.0** |
| `vision.rewards.left_camera_pointing.params.half_fov_deg` | 55.0 | **55.0** |

**`model_399` and its published gate (static in-view 0.7786, overall 1.0379) are unaffected.**

**Full offline suite: 353 passed** (351 before; two tests added).

---

## 3. A FOURTH SILENT-DEFAULT BUG

The first smoke run at the new triple reported its round trip at `core_median` despite the
default having been changed. Cause: **`baseline_estimate.recover_point_cam` carried its own
`method: str = depth_reduce.METHOD_CORE_MEDIAN`**, shadowing `depth_reduce.reduce_depth`'s.

That is the **fourth** instance of one pattern this week — a resolution- or method-dependent
default that does not follow its source:

| # | site | found in |
|---|---|---|
| 1 | `synthetic.render_sphere_view(image_size=(112,154))`, ignores `K` | Step 9 |
| 2 | `p3gen.IMG_H`, read from the sampler's own module scope | Step 9 |
| 3 | `labels.make_label(width=IMAGE_WIDTH, height=IMAGE_HEIGHT)` — **went live** | Step 9 |
| 4 | `baseline_estimate.recover_point_cam(method=METHOD_CORE_MEDIAN)` | **here** |

None raises. All produce quietly wrong output. `depth_reduce`'s docstring now names both
default sites and states they must move together. **The general fix is still unwritten:** these
are only found by comparing an output against what it should have been, and three of the four
were caught by an assertion nobody had written in advance.

---

## 4. `MIN_CORE_RADIUS_PX` NO LONGER BINDS AT NEAR — a Step 8 claim now false

`HANDOFF_STEP8` §2 stated the 1.0 px floor binds "at every resolution and standoff in this
study". True at 154x112. **Not true at the adopted resolution.** `fx` rose 53.92 -> 85.51, so
the sphere is ~1.6x bigger in pixels and `0.20 * r_mask` grew with it. Measured on the rendered
sphere at 224x126:

| Z | `r_mask` | `0.20 * r_mask` | regime |
|---|---|---|---|
| 0.30 m | 7.23 px | **1.445 px** | the **FRACTION** wins — floor idle |
| 0.50 m | 4.07 px | 0.814 px | floor raises the radius to 1.0 |
| 0.75 m | 2.76 px | 0.553 px | without the floor it collapses to the single-nearest-pixel fallback |

The old test carried the warning "if this ever exceeds 1 px the floor stops being
load-bearing". **It now does, at near.** `test_depth_reduce.py` asserts the per-standoff regime
explicitly, so the next move of either constant has to confront it.

Step 8's **far-standoff argument is unaffected** — it turns on 0.75 m, where the floor still
binds — but its blanket claim is now wrong and this is the record.

---

## 5. THE FINAL RUN — all eight gates PASS

`p3_results/smoke_final/` (analytic, CPU) and `p3_results/isaac_housing_hidden_final/`
(Isaac, housing hidden, 500 frames, exit 0, 383 s). No CLI overrides: the pinned constants
**are** the triple.

Live intrinsics `fx 85.5066` against `default_intrinsics(224,126)` = 85.5066, `cx,cy 112.00,
63.00`, `max|dK| = 0.00000`. Regime mix **0.606 / 0.144 / 0.250**, all inside +-7 pp.
303/303 CLEAR detected.

| # | gate | Step 9 (55.0, `core_median`) | **FINAL (52.640, `core_percentile`)** | bar |
|---|---|---|---|---|
| G1 | 3-D p95 | 3.153 | **2.252** | <= 6.690 |
| G2 | 3-D med | 1.491 | **1.049** | <= 4.739 |
| G3 | bearing p95 | 0.2036 | **0.1972** | <= 0.3721 |
| G4 | range p95 | 2.536 | **1.607** | <= 6.444 |
| G5 | mean du / dv | 0.0163 / 0.0024 | **0.0023** / 0.0097 | <= 0.15 |
| G6 | cam pose residual | 0.7617 | **0.7510** | <= 1.000 |

**Better on five of six.** Contract tests 1, 1b, 3 and 5 all re-close at the new triple
(test 1b: trend **-0.0044** where ray length would give +0.414).

**This run SUPERSEDES `HANDOFF_STEP9`'s**, which was at 55.0 deg throughout.

### `core_percentile` wins a fourth time

| method | med 3-D | p95 3-D | med \|range\| |
|---|---|---|---|
| **`core_percentile`** *(adopted)* | **1.049** | **2.252** | **0.548** |
| `centre_pixel` | 1.279 | 2.764 | 0.865 |
| `core_median` | 1.414 | 2.609 | 1.077 |
| `full_mask_median` | 3.929 | 5.277 | 3.823 |

Four independent real-renderer confirmations now (P3.5 §5 at 154x112, twice at 224x126 in
Step 9, and here). **O6 remains the place this could flip back**: at `n_core ~ 3` a 10th
percentile IS the minimum, and min-of-N is the fragile choice under real ZED depth noise, which
no sim measurement here can exhibit.

### A side-effect worth seeing

`vertical half-FOV` is now **36.382 deg** — the real ZED's own, exactly. At 154x112 / 55.0 it
was 46.09, and that 9.7 deg gap was the whole of the P0.6 disagreement. 16:9 pixels fixed the
aspect and the corrected field fixed the scale, so **the sim camera now reproduces the ZED
frustum in both axes**. The residual is the principal-point asymmetry Omniverse cannot model
(`cy` is +4.4 px low on the real sensor) — a shift, not a field. `test_labels.py` asserts this
against `atan((270/2)/183.23)` rather than a typed number.

---

## 6. Scope, state, and what is next

* **Changed:** the constants above, their tests, and four docstrings. `perception/labels.py`,
  `dual_piper_vision_env_cfg.py`, `p05_resolution_sweep.py`, `depth_reduce.py`,
  `baseline_estimate.py`, `dual_piper_teacher_obs.py`, `dual_piper_v5s_obs.py`, the three env
  cfgs, `eval_v5s.py`, `v5s_smoke.py`, and five test modules.
* **NOT changed:** the reward cone's VALUE (proved, §2), any checkpoint, any training run.
* **Nothing committed.**

**Deliberately not done, per the task:** the **v5-S gate check** — that is the next step, now
that the triple is confirmed by its own gates. The **roll screen was left OFF**, so this run is
the full +-180 deg draw (dev from home: median 72.0 deg, **62% of frames beyond +-45 deg**).
`HANDOFF_STEP9` §4's question — what roll distribution `v5-S` actually commands, and therefore
what the dataset should sample — is **still open and still unmeasured**, and it is the one item
that changes what the P4 main-set generator should build.

### Standing risk, unchanged since Step 6

**Nothing is committed, and the P3 scripts are untracked.** Steps 6-11 all depend on them, and
there is now no boundary between three sessions of work in those files. This is still the
cheapest high-value action available.
