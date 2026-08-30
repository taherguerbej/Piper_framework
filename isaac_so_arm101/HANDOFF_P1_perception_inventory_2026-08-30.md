# P1 — Perception inventory: what exists, what does not, and the output contract

Survey only. No pass/fail (per the brief). Nothing was written, trained, or launched;
one offline test run (193 tests, 5.8 s) and one arithmetic check were executed.

**Headline: perception is not a greenfield.** The non-learned pipeline is built and green,
the sim camera is validated at a corrected mount, the acceptance spec is already encoded in
code, and the dataset/wire contract is already *written* in `STAGE0_MODULAR_SPEC_2026-08-24.md`.
What is missing is narrower than the brief assumes: **a valid P0.5 result, the P0.6 frustum
labeller, the label generator, the network, and the adapter.**

---

## 1. Inventory

### 1.1 The non-learned perception package — `src/isaac_so_arm101/perception/`

Hardware-free, numpy/OpenCV only, no isaaclab import. **110 tests, all pass, 3.70 s**
(`env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/perception/tests/ -q`).

| module | lines | what it does | tests |
|---|---|---|---|
| `geometry.py` | 208 | transform helpers; **the mount constant** `LEFT_LINK6_TO_OPTICAL_POS/QUAT`; `T_link6_optical()`; `backproject(uv, z, K)` | 8 |
| `fk.py` | 94 | left-arm FK, joint params parsed from `dual_piper.urdf` at import | 4 |
| `detector.py` | 107 | ArUco detect + corner reprojection error; `DetectionResult` | 3 |
| `estimator.py` | 218 | `TargetEstimator`: two routes (centre-px+depth back-projection, and PnP), cross-checked at `ROUTE_DISAGREEMENT_MAX_M = 0.01`; `Estimate` dataclass; staleness cap 30; prior point | 4 e2e |
| `runtime_calibration.py` | 272 | measured-vs-nominal overrides **per parameter, parameter-passed** | 24 |
| `calibration.py` | 339 | hand-eye `AX = XB` solve | 10 + 15 LOO |
| `synthetic.py` | 211 | planar-homography ArUco renderer + **analytic ray/plane depth map** + pose sampler | (via e2e) |
| `bench.py` | 134 | source-agnostic bench protocol over an `(rgb, depth, joint_pos, surveyed_target)` iterator | 10 quality |
| `ros/detector_node.py`, `ros/estimator_node.py` | 83 + 108 | the deploy-side ROS wrappers | — |
| `live_detect_test.py` | 153 | real-camera check; prints the `implied_fx` line that found the 5.8 % intrinsics defect | — |

**`bench.py:22-24` already encodes the acceptance spec as constants:**
`BIAS_SPEC_M = 0.02`, `SIGMA_SPEC_M = 0.03`, `DETECTION_SPEC = 0.90`. P2 and P4 should
import these rather than restate them.

`test_p05_resolution_geometry.py` (30 tests) is offline coverage of the P0.5 sweep's
geometry — including `test_test_targets_land_inside_every_frustum`.

Also green today: `contract/tests` + `bridge/tests` + `rsl_rl_patches/tests` → **193 total, 5.79 s.**

### 1.2 The sim camera

Two live configs, and they are **not** the same camera:

| site | class | W×H | data types | focal | offset |
|---|---|---|---|---|---|
| `training/dual_piper_vision_env_cfg.py:245` | `TiledCameraCfg` | **98×70** | `rgb`, **`distance_to_image_plane`** | *solved* from the reward's `half_fov_deg` (55°) and aperture 20.955 | `URDF_OPTICAL_OFFSET_POS/QUAT` |
| `tasks/reach/dual_piper_joint_pos_env_cfg.py:39` | `CameraCfg` | 96×60 | `rgb`, **`distance_to_camera`** | hardcoded `7.34` | literal, lower precision |

`distance_to_image_plane` is the correct one — it is perpendicular Z, which is what
`geometry.backproject` expects and what the real ZED publishes. The `tasks/reach` config
uses `distance_to_camera` (radial), which is a different quantity; it feeds an old task,
not v5-R/v5-S, but it is a trap if reused.

**v5-R and v5-S have NO camera in their scene at all.** They are the modular envs and
consume the parametric stand-in only.

**Mount-offset agreement (P1.1's explicit ask):** `geometry.T_link6_optical()` **is**
cross-checked against a training constant — `test_geometry.py::test_zed_offset_matches_training_constant`
`ast`-parses `ZED_OPTICAL_OFFSET_POS/QUAT` out of `training/dual_piper_teacher_env_cfg.py:64`
and asserts equality. **But that is one pair out of thirteen copies, and it is not the copy
the render path uses** — see §3.

### 1.3 P0.5 — RUN, and INVALID. Fix identified, NOT applied.

`scripts/analysis/p05_resolution_sweep.py` (852 lines) is a complete implementation of what
P2 asks for, including the negative control:

* resolutions `[(98,70), (154,112), (224,168), (308,224), (448,322), (518,294)]` — exactly
  P2's candidate set — at three distances `near 0.30 / nominal 0.50 / far 0.75`
* all six cameras mounted at the identical offset and rendered **from one physics state**,
  so the resolution comparison is paired per pose
* N = distinct target poses (default 100/cell), not re-renders — the header argues this
  correctly: re-rendering one pose resamples only RTX noise and reports a floor near zero
* `--antialiasing Off` default, because IsaacLab's `RenderCfg` defaults to DLSS which renders
  internally at ~58 % of requested size — a confound correlated exactly with the variable
* **`--place-mount nudge` is P2.4's negative control, already built**: the camera prims spawn
  at a perturbed mount while placement and recovery keep the nominal one, so the verdict
  inverts and each resolution is *required* to recover the injected error
* a pre-registered analytic floor computed before the data existed
  (`p05_results/prereg_predicted_floor.py` → `.csv`, 18 rows) and a §6 checker in `analyse_p05.py`

**Run 1 (2026-08-20) is invalid and no conclusion may be drawn from it.** Every one of 72
cells was flagged: measured median 3-D error ~48–56 mm against a predicted floor of 0.17–4.8 mm.
Cause diagnosed in `p05_results/BLOCKER_arm_settling_2026-08-20.md`: `main()` composes the
optical frame **once**, after only 12 physics steps, and holds it for all 1200 poses while the
arm is still settling (~13 mm / 2.4°). Both controls die on the same path.

**The fix is not applied.** `p05_resolution_sweep.py:555-572` still reads exactly as the
blocker describes (`write_joint_state_to_sim`, then `for _ in range(12)`, then one composition
held as `CAM_P`/`R_OPT`). Script mtime 15:18, blocker written 16:00; untouched since.

The blocker's four fix steps stand, and [[isaaclab-state-readback-traps]] adds the number:
settle ≥ 5·τ ≈ 3 s ≈ 90 steps, not 12, and verify by finite-differenced position (`data.joint_vel`
is frozen non-zero at rest and will never converge).

### 1.4 P0.6 — confirmed absent, and a test asserts the absence

No frustum labeller exists. `contract/tests/test_stage0_contract.py:485` actively scans
`src/` and `scripts/` for `def *frustum*` / `class *Frustum*` and **fails when one appears**
("a frustum labeller now exists…"). Building P0.6 will trip that guard by design — it is a
tripwire, not a bug, and the test must be updated in the same change.

The spec for it is written (`TEACHER_STUDENT_STRATEGY_V2.md:843-876`), including the exit
criterion: the labeller must *disagree* with the 55° cone where geometry says it should.

### 1.5 Existing synthetic-image tooling

`perception/synthetic.py` renders a **planar ArUco marker** by homography with an analytic
plane-intersection depth map. That is the right tool for unit-testing the estimator without
hardware, and it is what `bench.py`'s only current source uses. It is **not** a substitute for
the sim renderer for P2/P3: the sim sweep's target is a *sphere* and the label chain runs
through PhysX, not through a homography.

---

## 2. The output contract, quoted from consuming code

### 2.1 What v5-S receives today

`training/mdp/dual_piper_v5s_obs.py`. Actor 23-D; terms 4 and 5 are the target:

| term | shape | produced by | semantics |
|---|---|---|---|
| 4 `target_bearing_cam` | (N,3) float32 | `dual_piper_v5s_obs.py:145` | **unit vector** `p_cam/‖p_cam‖` in the ROS optical frame (+Z forward, +X right, +Y down) |
| 5 `target_range_norm` | (N,1) float32 | `:160` | `clip(‖p_cam‖ / RANGE_NORM_M, 0, 1)`, `RANGE_NORM_M = 2.0` (`:74`) |

Both come from the single function `camera_target_geometry` (`:97`), which returns
`(p_cam, cos_angle, theta)` and is the **only** place the camera-to-target vector is computed —
the observation, all three shaping rewards and the in-view metric read it, so reward and gate
cannot disagree.

`p_cam = subtract_frame_transforms(optical_pos_w, optical_quat_w, target_pos_w)[0]`, where
`target_pos_w` is the **true commanded target** (`:114-119`). Privileged, sim-only.

**There is no staleness and no confidence on the searcher path.** The module states why
(`:36-38`): with no dropout modelled they would be constants. Detection dropout and the
track-after-loss memory feature (§6.2) are deliberately not modelled yet.

### 2.2 What v5-R receives today

`training/mdp/dual_piper_v5r_obs.py`. Actor 26-D; terms 4–7 are the estimate:

| term | shape | produced by | semantics |
|---|---|---|---|
| 4 `target_pos_rightbase` | (N,3) | `:99` | the **estimate**, in `right_base_link` |
| 5 `ee_to_target_rightbase` | (N,3) | `:116` | estimate − `right_link6` **origin** (never `ee_position()`, which adds 20 cm) |
| 6 `staleness` | (N,1) | `dual_piper_teacher_obs.py:355` | `min(s, 30)/30 ∈ [0,1]`, **saturates** |
| 7 `confidence` | (N,1) | `dual_piper_v5r_obs.py:137` | `0` if never fresh this episode, else `exp(-s/10)`. Explicitly a **PROVISIONAL stand-in** for P5 |

All four read one object: `env.dp_target_estimator.output_estimate` / `.output_staleness`.

### 2.3 The parametric stand-in, exactly

`training/mdp/dual_piper_teacher_obs.py:129` — `class estimated_target_position(ManagerTermBase)`.
It registers itself as `env.dp_target_estimator` at `:193`. Behaviour (`:280-337`):

* per-episode constant bias `~ U(−0.01, +0.01)` m per axis, resampled at `reset()`
* per-step Gaussian `N(0, 0.01 m)` per axis, **only while visible**
* visibility ⇔ angle(optical +Z, ray to true target) < `half_fov_deg` — the **circular 55° cone**
* **1-step delay**: the term outputs the previous step's estimate; staleness is delayed alongside
* not visible & acquired → freeze last valid value, `staleness += 1`
* **never acquired** → output the constant **centre of the command sampling box** (world frame,
  per env), `staleness` pinned at `STALENESS_CAP = 30.0`
* optional `force_visible` (eval only), i.i.d. `extra_dropout_prob`, and a two-state Markov
  burst chain — **all three default OFF**

### 2.4 The seam the real module plugs into

`adapter_estimate_to_rightbase` (`dual_piper_v5r_obs.py:52`) — four lines, world point →
`right_base_link`, and the only frame composition in that module. Its header states the
replacement plainly: *"when the real §7.1 adapter exists its input becomes `point_cam`
composed through `FK(left_q) @ T_link6_cam`, and nothing else in this file changes."*

The wire format is already specified — `STAGE0_MODULAR_SPEC_2026-08-24.md` §7.1–7.2:

```
point_cam(3) m · confidence(1) · valid(1) · route · disagreement_m · quality
```

| field | dtype/shape | frame | unit | range | stale semantics |
|---|---|---|---|---|---|
| `point_cam` | float32 (3,) | optical, origin at the left lens | m | ‖·‖ ∈ [0.10, 2.00] | **undefined when `valid = False`; the consumer must not read it** |
| `confidence` | float32 | — | — | [0,1], calibrated as **visible fraction** | always defined |
| `valid` | bool | — | — | — | `True` ⇔ a detection was produced **this step** |

§7.2 also specifies the six adapter steps, and flags step 4 (`target_pos_rightbase`) as a
*recommended change from the status quo* — the deployed observation builder
(`dual_policy_deploy.py:305-326`) still keeps the target in the ROOT frame.

**P3 note:** the per-frame dataset record and the loss are also already specified
(spec lines 389-390, 312, 342), including the label-authority rule: `point_cam*` must be
computed from the camera pose **recomposed at render time from `body_pos_w`** — never from a
frozen frame, never from `Camera.data.pos_w`. That is the P0.5 defect, written up as a rule.

---

## 3. Where "target position" is defined — rule 4 applied before writing code

### 3.1 The mount offset: 13 copies, 1 tested pair

| value | sites |
|---|---|
| `(-0.08374, 0.00111, 0.035)` / `(0.92388, 0, 0, -0.38268)` | `perception/geometry.py:64-65` · `training/dual_piper_teacher_env_cfg.py:64-65` · `tasks/reach/dual_piper_joint_pos_env_cfg.py:51-52` · `tasks/reach/piper_visual_reach_env_cfg.py:89-90` |
| `(-0.08374, 0.001113, 0.035)` / `(0.92388, 0, 0, -0.382683)` | `training/dual_piper_vision_env_cfg.py:131-132` · `scripts/analysis/{static_depth_test,sim_camera_verification,live_camera_view,target_pose_from_camera,predict_mount_error,static_camera_check,_probe_campose,_probe_render_frame}.py` |

Only the `geometry.py` ↔ `dual_piper_teacher_env_cfg.py` pair is guarded by a test. **The
copy the P0.5 sweep and every render check actually use — `URDF_OPTICAL_OFFSET_*` in
`dual_piper_vision_env_cfg.py` — is not covered by it.**

Numerically the two precisions agree to **3 µm and 0.00032°** (checked this session), so
nothing is broken today. It is a structural gap, not a live defect — but it is precisely the
shape of the 90° mount bug that survived for months, and P3's label generator will become the
14th consumer.

### 3.2 Other multi-site quantities

| quantity | sites | guarded? |
|---|---|---|
| `STALENESS_CAP = 30` | `teacher_obs.py:165` (30.0) · `estimator.py:96` (30) · `oscbf/dual_arm/v5r_deploy.py:66` (30.0) | **no** — `dual_policy_deploy.py` imports from `TargetEstimator`, `v5r_deploy.py` re-declares |
| 55° visibility cone | `v5s_obs.py:71 HALF_FOV_DEG` · the reward's `half_fov_deg` param | yes — contract test pins the two sites |
| pre-acquisition prior | sim: `box_center_w`, derived from the command ranges · deploy: `DEFAULT_PRIOR_POINT_BASE` (`estimator.py:92`) | yes, and **it already caught a live defect** |

On that last one — `test_stage0_contract.py::test_invariant_2_...` records that
`DEFAULT_PRIOR_POINT_BASE` is *named* `_BASE` but *holds* the ROOT-frame value, so
`prior_point_world` adds `OFFSET_LEFT` a second time and the deployed pre-acquisition prior
sits **0.15 m off in +y** from what the policy trained against. Two deploy-side tests lock the
defect in because they assert the deploy value against its own composition. **Still open.**

---

## 4. What P2 actually needs (not a P2 result — scoping only)

The P2 harness exists and does not need rewriting. What it needs is the blocker's fix
applied and a re-run:

1. pin the arm each iteration; settle **≥ 90 steps**, assert convergence by finite-differenced
   position, and print the step-12-vs-converged delta as the evidence for this bug
2. recompose `CAM_P` / `R_OPT` **inside** the pose loop, after `sim.step()` + `scene.update()`
3. report `max |CAM_P_pose − CAM_P_plan|` so the pinning is evidenced, not assumed
4. re-run main + both controls, and `analyse_p05.py` must return **no §6 flags** before any
   conclusion is written

Two deltas from the P2 brief, stated here rather than silently absorbed:

* **Bearing/range decomposition is present but raw.** The CSV carries `pix_err_px` and
  `depth_err_mm` (columns 35, 37) plus `err_x/y/z_mm`; angular bearing error and radial range
  error are derivable but are not currently reported as such. That is an `analyse_p05.py`
  addition, not a sweep change.
* **The absolute floor is optimistic by construction** and the script says so: in the main sweep
  the target is placed through the same `(CAM_P, R_OPT)` it is recovered through, so the mount
  cancels exactly. The resolution *comparison* is sound; the absolute number excludes mount
  error, real intrinsics error and real depth noise. A resolution whose sim floor already
  exceeds 2 cm is **falsified**; one comfortably under it is **not validated, only not yet
  excluded.** `--place-mount nudge` is what puts mount error back in.

Standing caveat carried from [[camera-intrinsics-open-defect]]: the real ZED's measured `fx`
is 5.8 % below the published value. That is a per-ray scale error and cannot be absorbed into
a rigid mount, so it will bias any sim→real transfer of a P2 number.

---

## 5. Bottom line

**Exists and is green:** the non-learned pipeline (110 tests), the acceptance spec as code,
the sim camera at a numerically verified mount, the P0.5 harness *including its negative
control*, the analysis + pre-registration tooling, the synthetic renderer, the wire format,
the dataset record spec, and the loss spec.

**Does not exist:** a valid P0.5 result; the P0.6 frustum labeller (its absence is
test-asserted); the label generator and its round-trip test; the dataset; the network; the
confidence head; the adapter (§7.2 steps 1–5 as a unit).

**Open defects that will bite the new work:** the 0.15 m prior-frame mismatch (§3.2), the
13-way mount-constant duplication (§3.1), and the 5.8 % real-`fx` error (`camera-intrinsics-open-defect`).

Nothing committed. No GPU run launched.
