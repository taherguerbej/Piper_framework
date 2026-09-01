# P3 — Perception dataset contract

**STATUS: APPROVED as the design baseline (2026-08-30).** O3 must be resolved before dataset
generation. Confidence (§11) and the P4 network head remain deliberately open pending data.

**Design only.** Nothing implemented, nothing trained, no frames generated, no policy or
deployment file touched. Every decision below is labelled **FROZEN**, **PROVISIONAL** or
**OPEN**; nothing is silently promoted from hypothesis to parameter.

Source of truth: the repository. Where `STAGE0_MODULAR_SPEC_2026-08-24.md` and the P2
findings disagree, the disagreement is stated at its site rather than resolved silently.

---

## 1. Objective

Fix the labels, the visibility definition, the depth handling and the split policy so that
150 k frames can be generated once and trusted. The failure mode this document exists to
prevent is the project's characteristic one: a silent frame / units / convention mismatch
that produces a plausible-looking dataset and is discovered only after a model trained on it.

P2 supplied two live examples in one week — a frozen camera pose and a half-pixel centroid
convention — so the discipline is not theoretical.

---

## 2. What P2 established (and what it did not)

**Established, and now load-bearing for this contract:**

| # | finding | consequence here |
|---|---|---|
| 1 | **154×112 is the measured optimum** — lowest 3-D median (3.159 mm) *and* p95 (4.460 mm) of six candidates | §7 resolution is FROZEN at 154×112 |
| 2 | Bearing improves ∝ 1/width; **range degrades** with resolution; they cross at 154×112 | more pixels are a *negative* lever above it; the floor saturates ~5.5 mm |
| 3 | The dominant estimator error is **depth reduction over the mask**, not resolution | §6 makes reduction a swappable interface |
| 4 | **κ = 0.73 is a property of the sphere, not the estimator** — implied κ spans 0.00 (any planar front face) to 2.73 (cube corner-on) | κ must not enter this contract in any form |
| 5 | The camera pose must be **recomposed at render time**; a frozen pose cost 17.244 mm / 3.0806° | §7 label authority, §12 tests |
| 6 | Pixel centres are at `i + 0.5`; `cx = W/2` sits on a boundary | §4 convention, FROZEN and tested |
| 7 | Both P2 gates pass; per-axis bias 1.9–3.9 mm, 3-D p95 4.46 mm at 154×112 | §10 early-abort bar, §12 acceptance |

**NOT established by P2, and therefore not usable as evidence here:**

* **Occlusion.** P2 never rendered an occluded target. It has **nothing** to say about
  `τ_lo` / `τ_hi`, visible fraction, or error-vs-occlusion. `STAGE0 §4.8` expected the
  P0.5 re-run to set these; **it did not, because the sweep does not contain the
  experiment.** They stay OPEN (§5).
* **Real images.** Every P2 number is a sim lower bound with exact GT pose and target.
* **Non-sphere targets.** §2.4 is a *numerical* result on synthetic shapes, not a rendered
  measurement, and is explicitly labelled as such in `HANDOFF_P2_cleanup` §3.

---

## 3. Dataset record schema — **FROZEN unless marked**

One record per rendered frame. `H, W = 112, 154`.

### 3.1 Inputs (what the network sees)

| field | dtype / shape | units | frame | range | role |
|---|---|---|---|---|---|
| `rgb` | `uint8 (112,154,3)` | — | image | 0–255 | **input** |
| `depth` | `float16 (112,154)` | metres | optical (z to image plane) | [0.01, 20.0] ∪ {0, nan} | **input** |

**`depth_valid` is NOT stored — it is derived** as
`finite(depth) ∧ depth > 0 ∧ 0.01 ≤ depth ≤ 20.0`, the configured `CAMERA_CLIPPING_RANGE`.
Storing it would be a second definition site for a quantity with one authority, and it costs
16.8 KB/frame (17 % of the record). **Deviation from `STAGE0 §4.1`**, which lists a stored
mask channel; the *tensor* fed to the network still has 5 channels
`[R, G, B, d_norm, mask]`, built at load time. FROZEN.

`d_norm = (clip(d, 0.10, 2.00) − 0.10) / 1.90`, fixed analytic constants, never dataset
statistics. Invalid pixels get `d_norm = 0` **and** `mask = 0` (`STAGE0 §4.1`). FROZEN.

### 3.2 Labels

| field | dtype / shape | units | frame | range | role |
|---|---|---|---|---|---|
| `point_cam_star` | `float32 (3,)` | metres | **ROS optical** | ‖·‖ ∈ [0.10, 2.00] | **label, authoritative** |
| `uv_star` | `float32 (2,)` | pixels, centre convention | image | may fall outside [0,W)×[0,H) | **label, derived** |
| `z_star` | `float32` | metres | optical z | = `point_cam_star[2]` | **label, derived** |
| `regime` | `uint8` | — | — | {0 CLEAR, 1 PARTIAL, 2 HIDDEN} | **label** (mask source) |
| `visible_fraction` | `float32` | — | — | [0,1] | **label** — see §5, OPEN |
| `in_frustum` | `bool` | — | — | — | **label** (§5) |
| `radius_m` | `float32` | metres | — | > 0 | **label** — the target's own radius (§13.1) |

`uv_star` and `z_star` are **derived from `point_cam_star` by projection, never measured**,
and a test asserts round-trip consistency (§12.2). They are stored so the loss can be
swapped without re-deriving, not because they carry independent information.

### 3.3 Metadata (diagnostics and reproducibility — never a network input)

| field | dtype / shape | units | frame | role |
|---|---|---|---|---|
| `episode_id` | `int32` | — | — | **split key** (§9) |
| `step_id` | `int32` | — | — | ordering within episode |
| `source` | `uint8` | — | — | {0 teacher, 1 sweep, 2 random} (§8) |
| `K` | `float32 (3,3)` | pixels | — | intrinsics actually used for this frame |
| `T_world_optical` | `float32 (4,4)` | m / — | world ← optical | **the recomposed render-time pose** |
| `target_pos_w` | `float32 (3,)` | metres | world | GT target centre |
| `left_q` | `float32 (6,)` | rad | — | arm posture, diagnostics only |
| `range_m` | `float32` | metres | — | `‖point_cam_star‖`, for binning |
| `bearing_deg` | `float32` | degrees | — | angle to optical +Z, for binning |
| `cam_pose_residual_mm` | `float32` | mm | — | `‖CAM_P_render − CAM_P_plan‖` — the P0.5 tripwire |
| `seed` | `int64` | — | — | scenario RNG seed |
| `render_settings` | `str` | — | — | AA mode + annotator names |

**Dropped from `STAGE0 §4.6`'s list:** none — but `occlusion_fraction` is renamed
`visible_fraction` (§5) and `frustum visibility` is split into `in_frustum` + `regime` so the
frustum test and the occlusion test are separately auditable. Two quantities, two fields.

**Deliberately absent, and this is the point:** camera pose is metadata, **never an input**
(`STAGE0 §4.1` — with pose in the input the network regresses through the pose prior and its
error becomes viewpoint-correlated, invisible in aggregate metrics and fatal at integration).
No world-frame quantity is a label. No joint state is a label.

---

## 4. Label definition — **FROZEN**

### 4.1 Conventions, stated once and tested

| item | value |
|---|---|
| frame | **ROS optical**, origin at the left lens |
| `+X` | image **right** |
| `+Y` | image **down** |
| `+Z` | **forward**, along the view axis |
| units | **metres**, unnormalised |
| intrinsics | pinhole, `u = fx·x/z + cx`, `v = fy·y/z + cy`, no distortion in sim |
| `fx = fy` | **53.9160 px** at 154×112 (55.0° horizontal half-FOV, square pixels) |
| `cx, cy` | **77.0, 56.0** = `W/2, H/2` |
| **pixel centre** | pixel `i` spans `[i, i+1)`; its **centre is `i + 0.5`**. `cx = W/2` therefore lies on a pixel **boundary**, not a centre |
| vertical half-FOV | **46.09°** at 154×112 (derived, not configured) |

**The half-pixel convention is the P2 finding and is normative here.** Any centroid computed
from `np.nonzero` / `cv2.connectedComponentsWithStats` indices is `−0.5` px on both axes and
**must** be converted (`+0.5`) before it meets `K`. This is now fixed in
`p05_resolution_sweep.py:526`, `target_pose_from_camera.py:196`,
`static_depth_test.py:438,448` and pinned by `test_pixel_centre_convention.py` (6 tests).
`sim_camera_verification.py:274` is deliberately unconverted (render-diff only; the offset
cancels).

### 4.2 Which representation is authoritative

**`point_cam*` is authoritative. `(u*, v*, z*)` are derived from it.**

Composed forward through the transform chain:

```
target_pos_w  (sim GT)
   └─ T_world_optical(render-time)⁻¹ ──► point_cam*        [AUTHORITATIVE]
                                          └─ project(K) ──► (u*, v*)
                                          └─ [2]        ──► z*
```

Rationale: `point_cam*` is the quantity the downstream contract carries (`STAGE0 §7.2`), it
is exact in sim, and it is defined for targets **outside** the image where `(u*, v*)` is
still defined by projection but meaningless as a pixel. Deriving the other two from it makes
disagreement impossible by construction; deriving `point_cam*` from `(u,v,z)` would make the
label depend on the intrinsics convention twice.

**This does not prejudge the network's output head.** `STAGE0 §4.3`'s keypoint+depth head
predicts `(u, v, z)` and back-projects — that remains the architecture recommendation and is
a P4 decision. The *dataset* is authoritative in `point_cam*` either way.

### 4.3 The target centre, and two corrections that are not the same thing

The label is the target's **centre**, never its near surface (`STAGE0 §4.5a`).

Two distinct systematic effects sit between a depth image and that centre. The Stage-0 spec
knows the first; **P2 discovered the second, and conflating them is the trap:**

1. **`r_offset` — near surface → centre along the ray.** For the 25 mm sphere this is
   +0.025 m. Geometry-specific, known exactly in sim.
2. **Reduction bias — the measured "near surface" is itself too far.** Reducing depth over
   an *extended* mask on a receding surface returns a value biased away from the near point.
   P2 measured 2.7–4.9 mm at 154×112–518×294 for the sphere, and showed it is
   **shape-dependent** (zero for any planar front face; 3× the sphere for a cube corner-on).

**Neither affects `point_cam*`.** The label comes from simulator ground truth, not from the
depth image. Both affect (a) the non-learned baseline P4 is judged against and (b) any
network route that reads `bilinear(depth, u, v)`. **That is why §6 is an interface and not a
constant.** FROZEN: no `r_offset` and no reduction correction is baked into any stored label.

---

## 5. Visibility / frustum labelling (P0.6) — **partly OPEN**

P0.6 does not exist. `contract/tests/test_stage0_contract.py:485` scans `src/` and `scripts/`
for `def *frustum*` / `class *Frustum*` and **fails when one appears** — a deliberate
tripwire. Building the labeller must update that test in the same change.

### 5.1 The frustum test — **FROZEN**

Rectangular, from the **actual intrinsics**, never the circular 55° cone:

```
in_frustum(point_cam) :=  z > z_near
                       ∧  0 ≤ u < W        with (u,v) = project(K, point_cam)
                       ∧  0 ≤ v < H
```

At 154×112 this is 55.0° horizontal / **46.09° vertical** half-angle — the vertical axis is
9° tighter than the cone, which is exactly the disagreement P0.6 exists to expose.

**The 55° cone is NOT retired.** It stays as v5-S's reward and gate definition
(`dual_piper_v5s_obs.py:71`), unchanged. Two masters, two definitions, enforced by test —
the same discipline as the nominal-vs-measured mount transform (`STAGE0 §7.7` invariant 4).
The exit criterion from `STRATEGY_V2 §P0.6` stands: **the labeller must disagree with the
cone where geometry says it should**; one that agrees everywhere is broken.

`z_near`: use `CAMERA_CLIPPING_RANGE[0] = 0.01 m`. **PROVISIONAL** — the physically
meaningful floor is the working range 0.10 m from `STAGE0 §7.2`, and which to use is a
one-line decision with no evidence either way yet.

### 5.2 Visible fraction and the three regimes — **OPEN**

The regime table from `STAGE0 §4.4`:

| regime | definition | position mask | (confidence target, if ever added) |
|---|---|---|---|
| CLEAR | `in_frustum ∧ visible_fraction > τ_hi` | 1.0 | 1.0 |
| PARTIAL | `in_frustum ∧ τ_lo ≤ visible_fraction ≤ τ_hi` | = `visible_fraction` | = `visible_fraction` |
| HIDDEN | `¬in_frustum ∨ visible_fraction < τ_lo` | **0.0 exactly** | 0.0 |

*(Note: `STAGE0 §4.4` phrases these in terms of `occlusion`; this document uses
`visible_fraction = 1 − occlusion` throughout so one quantity has one name and one polarity.
Substantively identical.)*

**`τ_lo`, `τ_hi`: OPEN.** `STAGE0 §4.8` expected the P0.5 re-run to set them from "the
occlusion fraction at which the geometric floor degrades past budget". **P2 does not contain
that experiment** — no frame in the sweep is occluded. The 0.10 / 0.90 starting values are
therefore still *unjustified by measurement* and are usable **for the smoke run only**,
exactly as §4.8 says. Setting them properly needs an occlusion sweep, which is a P4-era
experiment, not P3 work. **Marked OPEN; not invented.**

**How `visible_fraction` is computed: PROVISIONAL, two candidates.**

| method | definition | pro | con |
|---|---|---|---|
| **(a) mask-coverage** *(recommended)* | rendered target-mask pixel count ÷ unoccluded count for the same pose | measures what the network actually sees; handles self-occlusion, clipping and occluders uniformly | needs a second render with occluders removed, or a semantic/instance annotator |
| (b) geometric | analytic solid-angle overlap of target vs occluders | no second render | does not model the renderer, and P2's whole lesson is that the renderer is the authority |

Recommend (a). **Edge-of-image is handled by the same quantity** — a target half outside the
frame has `visible_fraction ≈ 0.5` with no special case, which is why coverage is preferred
to a separate clipping rule. `HIDDEN` therefore covers "outside frustum", "fully occluded"
and "clipped away" with one mechanism.

**Depth-validity interaction: FROZEN.** `visible_fraction` is computed on the **RGB/instance
mask**, never on depth validity. A target that is visible in RGB but has no depth return is
**CLEAR with a degenerate depth route** — a real and important case for the network to see,
and conflating it with occlusion would hide it.

---

## 6. Depth-reduction interface — **FROZEN as an interface, PROVISIONAL as a default**

**κ = 0.73 does not appear anywhere in this contract.** P2 showed it is a property of the
sphere: implied κ is 0.00 for any planar front face (flat disk face-on *and* tilted, flat
square, cube face-on), 0.40 for a cylinder, and **2.73 for a cube corner-on**. Baking it in
would, for a *planar* target such as the ArUco marker the deployed estimator detects today,
predict ~4.3 mm of correction where the truth is ~0 — injecting exactly the error it was
meant to remove.

**Correction to an earlier draft of this document.** An earlier version justified this by
appeal to "the eventual leaf target, closer to a tilted plane than a sphere". That was
wrong. `TEACHER_STUDENT_STRATEGY_V2.md:1204` states the foliage task is to *"displace leaves
aside and expose an occluded **fruit**"*, and `assets/foliage_gen/generator.py:93` gives
`fruit_radius_range = (0.02, 0.035) m`. **The end-goal target is approximately spherical and
close in size to the current 0.025 m sim sphere.** The argument for a swappable interface is
unchanged — and is in fact strengthened, because the three candidate targets (sphere, planar
ArUco, fruit) now span *both* extremes of the shape family rather than trending toward one.

### 6.1 The interface

```
reduce_depth(depth: (H,W), mask: (H,W) bool, uv: (2,), K) -> (z_metres, n_px_used, method_id)
```

One function, one call site, `method_id` recorded per frame in any artefact that uses it. It
sits **outside the dataset**: the stored `z*` label is simulator ground truth and does not
pass through it (§4.3). It is used by the non-learned baseline and by any network depth
route, both of which are P4 concerns.

### 6.2 Candidate strategies and their status

| strategy | status | evidence |
|---|---|---|
| **small fixed-radius neighbourhood** (median over pixels within `ρ ≤ 0.20 × mask radius`) | **A — baseline for P3/P4** | P2 §3.1: sphere error 5.341 → **0.138 mm** (39×), cube-45° 15.899 → 2.576 mm, still 9 px in the median at 154×112-equivalent sampling. Shape-independent, no correction constant |
| **centre-pixel depth** (`bilinear(depth, u, v)`) | **B — ablation** | the `STAGE0 §4.3` architecture's own route. P2's 0.10× row gives ~0 bias but n = 1 px, so noise rejection is untested |
| reduced-radius **percentile** (e.g. 10th) instead of median | **B — ablation** | plausible: the near surface is the minimum of the distribution. Untested here |
| **full-mask median** (status quo) | **B — ablation, as the negative control** | this *is* the P2 measurement; keep it as the thing to beat |
| **shape-aware fitting** (fit the sphere/plane, solve for the centre) | **C — future, real-leaf** | removes the term rather than shrinking it, but needs a shape model the leaf will not supply |

**The trade the baseline makes, stated:** fewer pixels in the reduction means less depth-noise
rejection. In sim, depth is nearly noiseless, so 0.20× is close to free; on the real ZED it is
not. **The 0.20× figure is PROVISIONAL and must be re-derived against real depth noise before
deployment** — it was chosen against a noiseless renderer.

**What P2 demonstrated vs what is proposed:** demonstrated — the reduction-radius/error curve
for a sphere and a cube-45° in a *numerical* simulation of the estimator, validated against
the sphere's rendered measurements for `n_core ≥ 25`. Proposed — everything about percentiles,
shape fitting, and real-depth behaviour. The numerical simulator is **not** a rendered
experiment and is not in the repository; it lives in a session scratchpad.

---

## 7. Data-generation procedure — **FROZEN**

### 7.1 Camera

Base: `DualPiperVisionEnvCfg` (`training/dual_piper_vision_env_cfg.py`), `num_envs = 16`,
`TiledCamera` on `left_link6`, ZED housing hidden before `sim.reset()` (it occludes 44.7 %).

**One change is required and is described, not applied:** `CAMERA_WIDTH/HEIGHT` are `98/70`
at `:88-89` and must become **`154/112`**. `focal_length` is *solved* from
`half_fov_deg` and `CAMERA_HORIZONTAL_APERTURE` at `:243`, so it follows automatically and
must not be hand-set. Nothing else in that file changes.

| requirement | how it is met | check |
|---|---|---|
| RGB not BGR | Isaac `rgb` annotator order is RGB | §12.1 |
| depth = `distance_to_image_plane` | already the configured `data_types` at `:253` — z to the image plane, which `geometry.backproject` expects; **not** `distance_to_camera` | §12.1 |
| depth-valid mask available | derived from the clipping range (§3.1) | §12.7 |
| intrinsics match 154×112 | read `cam.data.intrinsic_matrices` **per frame**, store it; never hard-code | §12.3 |
| pose recomposed at render time | compose from `body_pos_w`/`body_quat_w` **after** `sim.step()` + `scene.update()`; never `Camera.data.pos_w` or the prim's USD transform (both stale: link6 rest pose, 344.6 mm / 78.4°) | §12.10 |
| target and camera GT from the same state | read both in the same post-step block that produced the frame | §12.4 |
| anti-aliasing explicit | **`Off`**. IsaacLab's `RenderCfg` defaults to DLSS, which renders internally at ~58 % of the requested size and neural-upscales — the sampling density would not be the requested resolution | recorded in `render_settings` |

### 7.2 Settling — the P0.5 failure mode, not to be recreated

Every episode, before the first labelled frame:

* settle **≥ 180 physics steps (3.0 s ≥ 5 τ)**, τ = k_d/k_p ≤ 0.583 s on this robot;
* gate on **finite-differenced optical-origin motion**, never `data.joint_vel` — that
  readback is frozen non-zero at rest and a velocity gate can never converge;
* **abort rather than proceed** if the gate is not met;
* record `cam_pose_residual_mm` per frame and **reject any frame above a stated bound**.

P2's fixed harness achieved **0.1803 mm** across 1200 poses. **PROVISIONAL bound: reject
above 1.0 mm** — comfortably above what the fixed pipeline produces, tight enough that a
regression to the frozen-pose defect (17.244 mm) is caught on the first frame.

---

## 8. Data sources — **PROVISIONAL ratios, FROZEN roles**

| # | source | purpose | share | sampling | visibility coverage | v3? | labels |
|---|---|---|---|---|---|---|---|
| 1 | **frozen-v3 teacher rollouts** | on-distribution postures and target placements the deployed system actually visits | **40 %** | v3 policy drives the left arm; targets from its own command box | CLEAR-heavy, few tails | **yes, as a trajectory source only** | sim GT |
| 2 | **scripted camera sweeps** (`teacher_compat/left_arm_sources.py::ScriptedSweepLeftArm`, exists) | systematic bearing/range coverage a policy never produces | **30 %** | deterministic sweep over the 0.9 envelope | full bearing range, edge cases | no | sim GT |
| 3 | **randomised legal postures × wide target volume** | tails: placements outside v3's 0.15 × 0.25 × 0.20 m command box | **30 %** | uniform over the 0.9 envelope × a wider volume | HIDDEN and PARTIAL tails | no | sim GT |

Sources 2 and 3 have existing implementations (`ScriptedSweepLeftArm`, `RandomSearchLeftArm`,
`InDistributionSweepLeftArm` in `left_arm_sources.py`), so this is wiring, not new machinery.

**v3 is a data-coverage source and is NOT the perception teacher — FROZEN.** No image → v3
action target is created; no v3 output appears in any label. Every label in every source comes
from simulator ground truth. The only thing v3 contributes is *where the camera happens to be*.

**Regime balance.** `STAGE0 §4.6` specifies CLEAR 45 / PARTIAL 25 / HIDDEN 30, enforced by
rejection sampling on placement rather than post-hoc filtering. **Retained as PROVISIONAL** —
it depends on `τ_lo`/`τ_hi`, which are OPEN (§5.2), so the *balance* cannot be finalised
before the thresholds are. For the smoke run, sample and **report** the achieved distribution
rather than enforcing a ratio against provisional thresholds.

---

## 9. Splits — **FROZEN**

**Split by `episode_id`, 80 / 10 / 10.** Consecutive frames within an episode are
near-duplicates; frame-level random sampling leaks and would inflate validation by roughly an
order of magnitude. The split key is stored per record (§3.3) so the property is checkable
after the fact, not merely intended (§12.9).

**OOD set: 10 000 frames, separate generation run.** What makes it genuinely OOD —
**at least one axis must be outside the training support, not merely under-sampled:**

| axis | training | OOD |
|---|---|---|
| target placement volume | the §8 volume | placements **outside** it, incl. beyond 1.0 m range |
| left-arm posture | the 0.9 envelope as sampled | postures reachable but never sampled (held-out sub-region) |
| bearing | full sweep | bearings only at the frustum edge |
| episodes | seeds `A` | disjoint seed set `B` |

Held-out *seeds alone are not OOD* — they are a second validation split. The distinction
matters because `STAGE0 §4.7` metric 9 escalates to a pretrained backbone when
OOD ÷ in-distribution error exceeds 2.0×, and that trigger is meaningless if the OOD set is
merely in-distribution with different seeds.

---

## 10. Baseline loss — **PROVISIONAL: Option A**

Evaluated as asked:

| option | form | assessment |
|---|---|---|
| **A** | `Huber(point_cam − point_cam*, δ = 0.02 m)`, masked | **CHOSEN.** Directly optimises the quantity the downstream contract carries and the quantity every acceptance metric is stated in. One term, one number, no normalisation to get wrong |
| B | `MSE/Huber(u,v,z)` | Needs a pixel normalisation *and* a metre scale in the same objective; the gradient balance between them becomes a hyperparameter. Its advantage — bearing/range decomposition — is available *as a diagnostic* without putting it in the loss |
| C | the `STAGE0 §4.4` five-term stack (`L_pos + L_z + L_kp + L_heat + L_conf`) | Deferred. Four of five terms exist to support a keypoint head and a confidence head that P3 does not commit to |

**Chosen: A.** `Huber` rather than plain MSE, δ = **0.02 m** deliberately equal to the
deployment bias budget, so the loss is quadratic below the budget and linear (robust) above
it. Targets in **metres, unnormalised** — fixed analytic scaling, never dataset statistics, so
sim and deploy cannot drift apart via a statistic (`STAGE0 §4.4`).

**Deviation from `STAGE0 §4.4`, stated:** that spec's five-term stack is not adopted for the
baseline. The supervisor's direction is simple-first, and none of the four extra terms is
supported by a *measured* failure yet. They are recorded as the first escalations, in order:
`L_kp`/`L_heat` if localisation plateaus above the P2 floor, `L_z` if range error dominates,
`L_conf` only if §11 is answered.

**The mask is retained and is not optional — FROZEN.** HIDDEN frames contribute
`w = 0` exactly, not a small weight. Without it the network is explicitly trained to invent a
position for an absent target, which is the one failure nothing downstream can catch. This is
the *one* piece of the Stage-0 loss machinery that survives the simplification, and it costs
nothing.

**Early-abort bar (PROVISIONAL):** if the smoke run's median 3-D error on CLEAR exceeds
**3 × the P2 floor at 154×112** — i.e. **> 9.5 mm** against the measured 3.159 mm median —
stop and diagnose the labels or the frames, not the network.

---

## 11. Confidence — **RECOMMEND DEFER**

`STAGE0 §4.2/§4.4` specifies a confidence head regressing visible fraction. **Recommend
deferring it from the P3/P4 baseline**, on repository evidence rather than general principle:

1. **Its target is not yet definable.** The confidence label is `visible_fraction`, whose
   regime boundaries `τ_lo`/`τ_hi` are OPEN (§5.2) because P2 did not measure occlusion.
   Training a head against a target whose thresholds are provisional bakes a guess into
   learned weights.
2. **Its acceptance metric cannot be evaluated yet.** `STAGE0 §4.7` metric 5 — false-high-
   confidence on HIDDEN, the *headline safety metric* — thresholds at `τ_detect`, and
   `STAGE0 §10` states `τ_detect` and `N` are to be **tuned on the searcher's false-acquisition
   metric, never guessed**, and have "no precedent in this repository". So the head's headline
   metric is undefined until v5-S integration.
3. **The safety property it exists to provide is already obtained more cheaply**, by the
   HIDDEN mask (§10): a network never asked to guess a hidden position does not learn to.
   Confidence *reports* the risk; the mask *removes* it.

**Consequence, stated plainly:** without a confidence output the P6 adapter cannot synthesise
`valid` from the network alone, so the `STAGE0 §7.4` staleness state machine has no fresh/hold
trigger from perception. **That is a real gap and it lands on P6, not P3.** Interim options —
both OPEN, neither adopted here — are a geometric fallback (`in_frustum` on the predicted
point) or retaining the deployed ArUco estimator's `quality` signal alongside.

**The data does not foreclose it.** `visible_fraction` and `regime` are stored in every record
(§3.2), so adding the head later is a training change, not a regeneration. That is the reason
to keep the labels while deferring the head.

---

## 12. Required tests — before a single frame is generated

Mutation column: how each test fails if the implementation reverts the defect it guards.

| # | invariant | test | fails under mutation … |
|---|---|---|---|
| 1 | RGB is RGB, depth is `distance_to_image_plane` | render a known-coloured target off-centre; assert the red channel dominates and that depth at the centroid equals the analytic **z**, not the ray length | swapping to BGR flips channel dominance; `distance_to_camera` makes the error grow toward the image edge |
| 2 | `uv*`/`z*` round-trip `point_cam*` | `backproject(project(p, K), z, K) == p` to 1e-9 over random points | any convention drift between projection and back-projection |
| 3 | intrinsics match the resolution | assert `fx == W/2/tan(55°)` and `cx,cy == W/2,H/2` against the **per-frame stored `K`** | a resolution change that does not propagate to `K` |
| 4 | **label recomposition** — label uses the render-time pose | compose GT forward through `T_world_optical`, render, recover backward through the pipeline, assert agreement | **this is the P0.5 mutation**: freeze the pose before settling and the residual jumps from 0.18 mm to ~17 mm; the test fails on the first frame |
| 5 | **no stale camera pose** | assert `T_world_optical` ≠ the value derived from `Camera.data.pos_w` and from the prim's USD transform, and that `cam_pose_residual_mm` < 1.0 | reverting to either stale source shifts the pose by 344.6 mm / 78.4° |
| 6 | frustum classification | targets placed just inside/outside each of the four image edges and near/far planes flip `in_frustum` at the boundary | using the circular 55° cone instead lets a target 50° off-axis vertically classify as visible when it is outside the 46.09° render field |
| 7 | CLEAR/PARTIAL/HIDDEN consistency | `regime` is a pure function of `(in_frustum, visible_fraction, τ_lo, τ_hi)`; no frame is CLEAR with `visible_fraction < τ_hi` | a post-hoc filter that reassigns regimes decouples label from definition |
| 8 | depth validity | invalid pixels have `d_norm == 0` **and** `mask == 0`; no NaN reaches the tensor | dropping the mask channel makes "0.10 m away" and "no return" the same input |
| 9 | **target-centre correction** | the geometric route on a synthetic sphere recovers the **centre** to < 1 mm (`STAGE0 §4.5a`) | omitting `r_offset` leaves a −25 mm bias along the ray — larger than the whole 20 mm budget |
| 10 | **pixel-centre convention** | extend `test_pixel_centre_convention.py` to the dataset labeller | reverting to index-mean puts a constant 0.707 px = ~6.6 mm bias at 0.5 m into every label |
| 11 | **episode-level split integrity** | no `episode_id` appears in more than one split; assert on the manifest | frame-level shuffling puts near-duplicate frames in train and val |
| 12 | metadata reproducibility | regenerate N frames from a stored seed; assert byte-identical labels | an unseeded RNG anywhere in placement |
| 13 | **no world-frame label** | import-graph / schema scan: no field consumed as a label is expressed in world frame | `target_pos_w` silently promoted from metadata to label |

Tests 4, 5, 9 and 10 are the four that guard defects this project has **actually shipped**.
They are not hypothetical.

Test 6 requires the P0.6 labeller, which requires updating the `test_stage0_contract.py:485`
tripwire in the same change (§5).

---

## 13. Dataset size — **PROVISIONAL, sizes retained, one addition**

At 154×112 a record is **101.1 KB raw** (RGB uint8 50.5 + depth f16 33.7 + derived mask 16.8),
or **84.3 KB stored** since the mask is derived. PNG-compressing RGB roughly halves the RGB
term again.

| set | frames | episodes | raw | stored (mask derived) |
|---|---|---|---|---|
| smoke | **5 000** | ~100 | 0.48 GB | 0.40 GB |
| main | **150 000** | ~3 000 | 14.5 GB | 12.1 GB |
| OOD | **10 000** | separate run | 0.96 GB | 0.80 GB |

**Retained, and the storage argument that motivated the original caution has evaporated:**
`STAGE0 §4.6` worried about a 22× storage spread across candidate resolutions (5 GB → 114 GB).
At the chosen 154×112 the whole main set is **12 GB**, so storage no longer constrains the
decision in either direction.

**Addition — a scaling checkpoint, so 150 k is a ceiling and not an assumption.** The model is
a 0.6 M-parameter CNN doing single-blob centroid regression; there is no evidence in this
repository that it needs 150 k frames. **Train the baseline at 20 k and 50 k first and report
validation error at each.** If 50 k is within noise of 20 k, generating the remaining 100 k
buys nothing and the budget is better spent on the occlusion sweep that `τ_lo`/`τ_hi` actually
need. This is the "do not increase dataset size because more is better" discipline applied in
the other direction — 150 k is not *justified* by anything yet, it is merely inherited.

### 13.1 Target size — the main set is **5 cm only**. DECIDED; the original reason was wrong

The decision stands. The argument it was made on does not, and the difference matters for
anyone tempted to reopen it.

**What P4 TEST 4 measured** (`P4_VALIDATION_RESULTS_2026-08-31.md`), paired — both sizes
rendered at the *same* placement, 30 placements per distance, 240 detected frames:

| Z | metric | 5 cm | 3 cm | paired Δ | 95 % CI | sign p |
|---|---|---|---|---|---|---|
| 0.50 m | bearing | 1.21 mm | 1.55 mm | **+0.41** | [+0.02, +0.66] | **0.043** |
| 0.50 m | range | 1.42 mm | 1.31 mm | +0.02 | [−0.55, +0.21] | 0.585 |
| 0.50 m | **total** | 2.04 mm | 2.38 mm | **+0.05** | [−0.39, +0.56] | **0.855** |
| 0.30 m | total | 1.29 mm | 0.99 mm | +0.00 | [−0.24, +0.14] | 0.855 |

The prior analysis (`HANDOFF_P4_prep_and_target_sizing_2026-08-31.md` §4.1) predicted a
**+0.89 mm (+45 %)** total degradation from 5 cm → 3 cm. Measured: **+0.05 mm, CI spanning
zero, p = 0.86 — not detected.** Only the bearing term degrades as predicted, and by about a
third of the predicted amount. The test was falsifiable and it fired: §4.1's stated
precondition (ρ identical across sizes) *does* hold — `n_core` is 3.0 px, at the 1.0 px floor,
in ~100 % of frames in all eight cells — so the divergence is attributable to the model, not
to a broken premise.

**The load-bearing claim is false.** §4.1 held that target size and resolution are the same
knob, so a 3 cm target at 154×112 should behave like a 5 cm target at 92×67. Footprints match
by construction *and in the render* (n_mask 9.0 vs 8.5 at 0.5 m; 24.5 vs 24.5 at 0.3 m), so the
comparison is fair. The errors do not:

| Z | total, 3 cm @ 154×112 | total, 5 cm @ 92×67 | paired Δ | 95 % CI | sign p |
|---|---|---|---|---|---|
| 0.50 m | 2.38 mm | 3.63 mm | **+1.63 mm** | [+0.70, +1.87] | **0.0003** |
| 0.30 m | 0.99 mm | 2.21 mm | **+1.07 mm** | [+0.74, +1.27] | **0.0014** |

The low-resolution arm is worse by **roughly the entire 2.0 mm error floor**, at matched
footprint, on identical placements. The mechanism: across the eight cells a **41×** span in
footprint moves the centroid error only **1.60×** in the pixel domain, but **4.62×** in mm.
Almost all of the mm spread is the `Z / f_px` conversion — and **size moves footprint only,
while resolution moves footprint *and* `f_px`.** That missing factor is exactly what the
equivalence assumes away.

So: **5 cm only, on §2's "either commit to (c) or stay clean on (a)" argument**, which TEST 4
leaves untouched. Not on a size-penalty argument — the penalty is real but roughly a third of
what was claimed, and reversible in any case at ~2.5 h (TEST 0).

> ⚠ **§4.1's table must not be used to size an error budget.** Its 5 cm total is right only by
> cancellation of two offsetting term errors (bearing over-predicted 1.89 vs 1.21 mm, range
> under-predicted 0.64 vs 1.42 mm), and its flagged "counterintuitive" inverted-range result is
> **not reproduced** by the renderer (+0.02 mm, p = 0.585). Re-derive the floor model carrying
> `f_px` explicitly, or quote measurements.

### 13.2 Held-out size eval set — **3 / 4 / 6 cm**, generated alongside the main set

Contract item 7.4, retained and upgraded from nice-to-have to load-bearing. §13.1 leaves the
size penalty an **open measured question** rather than a settled analytic one, and the main set
deliberately contains one size, so nothing in it can answer how the network generalises across
radius. This set is the only instrument that can.

| set | frames | radii | role |
|---|---|---|---|
| size-eval | **10 000** (≈3 300 per radius) | 0.015, 0.020, 0.030 m | **held out — never trained on** |

* Radii bracket the main set's 0.025 m on both sides, spanning the end-goal fruit range
  (`fruit_radius_range = (0.02, 0.035) m`, §3.2 note).
* Same generator, same seed discipline, same episode-keyed split (§9) — a separate run, with
  `radius_m` (§3.2) varied per episode and recorded per frame.
* Placement distribution held identical to the main set, so radius is the only variable.
* Near-free: TEST 0 measured ~0.027 h / 100k frames of render, and this set is 10 k.

---

## 14. Open questions

| # | question | blocks | why it is open, not guessed |
|---|---|---|---|
| **O1** | **`τ_lo`, `τ_hi`** (visible-fraction regime boundaries) | regime labels, mask weights, any confidence target | `STAGE0 §4.8` expected P0.5 to set them; **P2 contains no occluded frame**. Needs an occlusion sweep. 0.10/0.90 for smoke only |
| **O2** | **`visible_fraction` computation** — mask-coverage (recommended) vs geometric | the labeller | needs a decision on whether a second occluder-free render or an instance annotator is available |
| **O3** | **Q1: what is the physical target?** THREE candidates, not two — see below | `r_offset`, the depth-reduction default, the sim asset, real transfer | `STAGE0 §10 Q1`, still open. **P2 sharpens it:** a planar ArUco has ~0 reduction bias where a sphere has 2.7–4.9 mm — *opposite* depth-error structure, not merely different |
| **O4** | **Real ZED vertical half-FOV: 36.4° or 37.3°?** | the sim↔real frustum comparison | `STRATEGY_V2 §P0.6` records 36.4°; `dual_piper_v5s_obs.py:94` uses 37.3°. Unreconciled; neither is this document's to pick |
| **O5** | `z_near` for the frustum test: 0.01 m (clipping) or 0.10 m (working range) | edge-case regime labels | no evidence either way |
| **O6** | the 0.20× reduction radius against **real** depth noise | the P4 baseline's real-world validity | chosen against a noiseless renderer |
| **O7** | Does deferring confidence (§11) leave P6 without a `valid` signal it needs? | the P6 adapter | a P6 decision; flagged here because P3 is what defers it |
| **O8** | Carried from P1: the 13-way mount-constant duplication; the 0.15 m prior-frame mismatch (`STAGE0 §4.5b`); the real ZED's 5.8 % `fx` error | labels via `T_link6_optical`; sim→real transfer | all pre-existing, none introduced here; the prior-frame defect must be fixed before P6, not before P3 |

### 14.1 O3 in full — the three candidates

`C2_CALIBRATION_TARGET_DECISION_2026-08-18.md` does **not** answer this: it is scoped, in its
own words, to *"the hand-eye calibration target only"*. Conflating the calibration fiducial
with the reach target would be a category error.

| candidate | geometry | `r_offset` | reduction bias | status in repo |
|---|---|---|---|---|
| **(a) 5 cm red sphere** | sphere, r = 0.025 | +0.025 m | 2.7–4.9 mm (P2, measured) | what the sim renders today (`TARGET_MARKER_RADIUS`) |
| **(b) 150 mm planar ArUco** | plane | **0** | **~0** | what `perception/detector.py` + `estimator.py` detect on the real rig today |
| **(c) fruit on the foliage plant** | sphere, r = 0.02–0.035 | +r, per-instance | sphere-like | **`assets/foliage_gen/` — already built (2026-07-30), never used outside its own package** |

**The end goal is (c).** The foliage generator makes leaves individually movable PhysX
articulation links precisely so one arm can displace them to expose the fruit; fruit are
attached by a fixed joint because the task is *exposing*, not detaching.

**Two consequences worth weighing before deciding:**

1. **(a) is a good proxy for (c), and a poor proxy for (b).** Fruit radius 0.02–0.035 m
   brackets the current 0.025 m sphere. If the perception target is ultimately the fruit,
   the existing sim asset is close to right and P2's numbers transfer; the ArUco is the
   outlier, and it is an *interim* deployment fiducial rather than the task target.
2. **`foliage_gen` has an `occlusion_bias` knob (0–1) that biases fruit-slot selection toward
   occluded positions**, with a documented leaf-count trend. That is a ready-made source of
   *genuine rendered occlusion* — which is exactly the experiment **O1** needs and the thing
   P2 does not contain. Resolving O3 toward (c) would therefore also unblock `τ_lo`/`τ_hi`
   rather than leaving them provisional.

**Not a recommendation to adopt (c) now.** It raises questions this contract has not costed:
the fruit is one of several in frame (an identity/association problem the single-target label
schema in §3 does not model), the plant adds articulation to every episode, and `foliage_gen`
has never been run inside a training env. Flagged as the decision's real shape, not resolved.

---

## 15. Implementation order

Nothing below is started. Each step is gated on the previous one.

| # | step | gate to pass before continuing |
|---|---|---|
| 1 | Decide **O1, O2, O3** (or accept smoke-only provisionals for O1) | written decision |
| 2 | `CAMERA_WIDTH/HEIGHT → 154/112` in `dual_piper_vision_env_cfg.py` | test 3 passes; `focal_length` still *solved*, not hand-set |
| 3 | **P0.6 frustum labeller** + update the `test_stage0_contract.py:485` tripwire | test 6 passes **and disagrees with the 55° cone where geometry says it should** |
| 4 | Label generator with render-time recomposition + the settling gate | tests 1, 2, 4, 5, 9, 10 pass |
| 5 | Regime labeller (`visible_fraction`, `regime`) | tests 7, 8 pass |
| 6 | Record writer + manifest + split assignment | tests 11, 12, 13 pass |
| 7 | **Smoke dataset, 5 000 frames** | forward/backward round-trip within tolerance; achieved regime distribution *reported*; a few frames inspected visually |
| 8 | Compare the smoke set's non-learned floor against P2's 154×112 numbers | within a stated factor of the 3.159 mm median — this is the check that the generator and the sweep agree |
| 9 | Only then: 20 k → 50 k scaling check → main set | §13 |

**Step 8 is the one that matters.** The P2 sweep and this generator are two independent paths
to the same geometry; if they disagree, one of them is wrong and it is far cheaper to find out
at 5 000 frames than at 150 000.

---

### Decision summary

**FROZEN:** 154×112 and its intrinsics · ROS-optical convention and the `i+0.5` pixel-centre
rule · `point_cam*` authoritative, `(u*,v*,z*)` derived · render-time pose recomposition and
the settling gate · RGB-not-BGR, `distance_to_image_plane`, derived depth-valid mask ·
rectangular frustum test (cone retained separately for v5-S) · depth reduction as a swappable
interface with no κ anywhere · v3 as coverage source only, never a perception teacher ·
episode-level splitting · the HIDDEN position mask at exactly zero · geometric augmentation
forbidden.

**PROVISIONAL:** Option-A loss and δ = 0.02 m · 0.20× reduction radius · source ratio
40/30/30 · regime balance · dataset sizes with a 20 k/50 k scaling checkpoint ·
`cam_pose_residual_mm < 1.0` · `z_near`.

**OPEN:** `τ_lo`/`τ_hi` · `visible_fraction` method · the physical target (O3) · the real ZED
vertical FOV · the reduction radius under real depth noise · confidence and its P6 consequence.
