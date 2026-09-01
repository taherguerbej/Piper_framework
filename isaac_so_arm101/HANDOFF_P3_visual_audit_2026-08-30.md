# P3 smoke set — visual & representativeness audit. It is a verified GEOMETRY dataset, not a perception-learning dataset.

**AUDIT ONLY. Nothing was modified, no data regenerated, nothing trained.** Every number below
is measured from the stored artefacts (`p3_results/smoke/smoke.npz`, `manifest.csv`) or from the
source that produced them — not inferred from the overlay screenshots.

**Headline:** the label contract is validated and should be inherited unchanged. The *visual
content* is a flat grey void with one or two analytic spheres. It is right for what it was built
for and wrong as a P4 training basis, on two independent axes (renderer/context, and placement
distribution). **One renderer-side preparation step is required before main generation** (§9).

Companion to `HANDOFF_P3_label_generator_2026-08-30.md` (what was built and how it was verified)
and `P3_LABEL_SPEC_AND_PREREG_2026-08-30.md` (the label spec and the pre-registered gates).

---

## 1. Exact contents of a raw RGB frame

`smoke.npz['rgb']`, `uint8 (500, 112, 154, 3)`. Census over all 8,624,000 pixels:

| content | pixels | share |
|---|---|---|
| background — **exactly one** value `(200, 200, 200)` | 8,563,895 | **99.303 %** |
| green-dominant (occluder) | 46,428 | 0.538 % |
| red-dominant (target) | 13,677 | 0.159 % |
| anything else | **0** | 0 % |

282 distinct RGB triples across all 500 frames, and every one of them is a Lambert shading ramp
on one of the two spheres (`synthetic._shade`, `0.35 + 0.65·λ`).

**No crosses or markers are baked into the stored RGB** — measured, not assumed: the array
contains **0** pure-white `(255,255,255)` and **0** pure-black `(0,0,0)` pixels, and the only
achromatic value present is 200. `save_overlays` / `_cross`
(`scripts/vision/p3_generate_smoke_dataset.py`) draw on an upscaled **copy**
(`np.repeat(...)`), never on `f["rgb"]`.

## 2. Exact contents of a raw depth frame

`smoke.npz['depth']`, `float16 (500, 112, 154)`, `distance_to_image_plane` — the optical **z**,
not ray length (`synthetic._sphere_depth_on_grid` builds the ray with `dz = 1`, so the ray
parameter *is* z; `geometry.backproject` is only correct for z).

| property | value |
|---|---|
| finite depth pixels | 60,105 (**0.697 %**) |
| NaN pixels | 8,563,895 (99.303 %) |
| exact zeros / negatives | **0 / 0** |
| finite range | 0.0809 – 0.7896 m |
| finite on red (target) pixels | **100.00 %** |
| finite on green (occluder) pixels | **100.00 %** |
| finite on background pixels | **0.00 %** |

The depth image carries **both** spheres. Background is *no return* (NaN), never 0.0 — 0.0 is a
legal reading inside a clipped range and must not double as absence. There is no ground plane,
no sky geometry and no robot in depth.

## 3. Target vs occluder vs background/robot

| object | source | colour | in RGB | in depth | per frame |
|---|---|---|---|---|---|
| target sphere, r = 0.025 m | `Sphere(p_cam, RADIUS_M)` — `p3_generate_smoke_dataset.py:211-212` | `(1.0, 0.05, 0.05)`, the `Sphere` default = `TARGET_MARKER_COLOR` → **red, always** | yes | yes | always 1 (may be split) |
| occluder sphere, r ∈ [0.03, 0.06] m | `_occluder_for` — `:174` | `(0.10, 0.55, 0.20)`, passed explicitly → **green, always** | yes | yes | 0 or 1 |
| background | `BACKGROUND_RGB` constant | flat grey 200 | yes | **NaN** | — |
| wrist / ZED housing / mount / any Piper link | — | — | **absent** | **absent** | **0** |

`synthetic.render_sphere_view` rasterises **only** `target` plus `occluders` over a constant
background. `fk.left_base_to_link6` is used **solely to compute the camera pose**
(`sample_camera_pose`), never to draw the arm.

Connected-blob counts, measured per frame:

| regime | n | red blobs | green blobs |
|---|---|---|---|
| CLEAR | 300 | 1 × 300 | 0 × 300 |
| PARTIAL | 75 | 1 × 66, **2 × 8, 3 × 1** | 1 × 75 |
| HIDDEN | 125 | 0 × 125 | 1 × 59, **0 × 66** |

Two facts that the screenshots do not show: **9 of 75 PARTIAL frames have the target fragmented
into 2–3 visible pieces** by the occluder, and **66 frames are entirely empty** — uniform grey,
all-NaN depth, zero objects.

**No semantic or instance mask is stored.** The stored keys are exactly
`rgb, depth, point_cam_star, uv_star, regime, visible_fraction, position_weight, in_frustum,
T_world_optical, left_q, episode_id, K`. The renderer *computes* a true target mask
(`nearest_is_target`) but keeps **only its scalar ratio**; the mask, the occluder pose and the
footprint count are all discarded.

## 4. How PARTIAL is produced — and exactly what it proves

`_occluder_for` (`:161-183`) rejection-samples the occluder's lateral offset, **re-rendering each
time**, until the *rendered* coverage lands in `[τ_lo, τ_hi]`. Rejection on the render rather than
on an analytic overlap, because contract §5.2's whole argument is that the renderer is the
authority on what is visible.

Verified across **all 75** PARTIAL frames:

| check | result |
|---|---|
| occluder nearer than target (median z_green < median z_red) | **75 / 75** |
| `visible_fraction` span | exactly [0.100, 0.900] = [τ_lo, τ_hi], median 0.557 |
| `uv*` (the true centre) lands on **visible red** | 40 / 75 |
| `uv*` lands on **the occluder** — target centre physically hidden | **35 / 75** |
| `uv*` lands on background | 0 / 75 |

`|uv* − centroid of visible red pixels|`, in pixels:

| set | min | median | p95 | max | > 0.5 px | > 1.0 px |
|---|---|---|---|---|---|---|
| PARTIAL (75) | 0.185 | **1.238** | — | **4.352** | 64/75 | 44/75 |
| CLEAR control (300) | — | **0.154** | 0.409 | 0.645 | — | — |

**What this proves.** `point_cam_star` is the true geometric centre of the red target, not the
centroid of its visible pixels. An implementation that had quietly regressed to "centre of the red
blob" would agree to ~0.15 px on PARTIAL frames as it does on CLEAR ones; instead it disagrees by
1.24 px median and 4.35 px worst case — and it survives **35 cases where the visible-centroid
answer is not even defined in the right place**, because the centre is behind the occluder. The
depth ordering is correct in every frame, so the occluder is genuinely in front and the coverage
ratio means what it says.

## 5. Target identity, and whether colour is a shortcut

| detector | green px | background px | red px |
|---|---|---|---|
| permissive `(r > max(g,b) + 10) ∧ (r > 60)` | **0 / 46,428** | **0 / 8,563,895** | 13,677 / 13,677 (100 %) |
| strict `r>110 ∧ g<90 ∧ b<90 ∧ (r − max(g,b))>40` | **0 / 46,428** | 0 | 13,438 / 13,677 (98.3 %) |

Value ranges are disjoint: red `r ∈ [91,254]`, `g,b ∈ [4,12]`; green `r ∈ [8,25]`, `g ∈ [49,140]`,
`b ∈ [17,50]`; background a single grey 200.

* **Confusion is impossible under any tested condition.** Not one pixel in the set can misfire.
* **Identity is encoded by colour and by nothing else.** No semantic/instance mask is stored (§3);
  the geometric truth is discarded down to a scalar.
* The current detector *is* literally "find the red object" (`baseline_estimate.detect_red_blob`).
* **This does not matter for P3 label validation.** Labels are simulator ground truth composed
  through `T_world_optical`; **no label passes through the image**, so a colour-based recovery
  path cannot corrupt one. It is the recovery half of the round trip and the non-learned baseline
  — nothing more.
* **It would be an unacceptable shortcut for P4.** A network can solve this dataset with a
  one-pixel red-channel threshold. There is no same-colour distractor, no semantic label, and the
  single distractor present is separable by a linear channel comparison. Nothing learned on it
  transfers to a scene where the target is not the only red thing.

## 6. Wrist / EE / camera-housing visibility

**Absent from P3 entirely — 0 pixels, by construction** (§3).

P2's Isaac scene, for contrast (`p05_resolution_sweep.SceneCfg`): ground plane + dome light + the
full `DUAL_PIPER_CFG` robot + the target. `hide_zed_housing` hides **exactly one prim** —
`Robot/left_zed_camera_center/visuals` — because it occludes 44.7 % of the frame. **Every other
robot link stays visible.**

Measured on the saved P2 figures at 154×112, after undoing the ×4 nearest-neighbour upscale:

| frame | target px | dominant background | **non-target, non-background structure** |
|---|---|---|---|
| near | 60 | 93.3 % | **1101 px (6.4 %)** |
| nominal | 23 | 93.5 % | **1101 px (6.4 %)** |
| far | 12 | 93.5 % | **1101 px (6.4 %)** |

Identical at 1101 px across all three distances (which share one arm posture and differ only in
target range) ⇒ **static in the camera frame** ⇒ rigidly attached to the wrist. In the colourised
depth figure that wedge renders at the **turbo minimum (blue) while the target renders at the
maximum (red)**: it is the *nearest* thing in the image, entering from the bottom-right corner
with valid depth returns. That is near-field robot geometry, not the ground plane. P2's background
is also not flat — `(242,242,242)` dominant with gradients, 66–115 distinct colours per frame,
against P3's single value 200 and 282 colours over 500 frames.

> **Is P3 currently showing a realistic camera view?** **No.** It is a flat grey void with one or
> two analytic spheres, missing ~6.4 % of near-field self-geometry, all lighting, all background
> structure, and every depth-validity artefact.
>
> **Should P4 frames include the robot/wrist/camera geometry?** **Yes.** The real ZED sees it in
> every frame; it is static in the camera frame, so a network trained without it meets a
> permanent, novel, near-field occluder at deployment covering ~6 % of the image — right where a
> wrist camera's approach axis points. **P2 hiding the housing was correct for a resolution
> measurement** (a constant occluder only wastes sampling) **but that is a measurement decision,
> not a distribution decision.** It must be re-made explicitly for training, not inherited.

## 7. Analytic renderer — what it validates and what it does not

**VALIDATED** (and cross-checked against P2 to 6 % on bearing / 15 % on range with the estimator
matched — `HANDOFF_P3_label_generator` §2.1):

* label geometry and the forward composition through `T_world_optical`
* the projection convention, and `project`/`backproject` as exact inverses
* the `i + 0.5` pixel-centre rule (mean du/dv **+0.006 / −0.003 px**)
* `in_frustum` / regime logic, including its deliberate disagreement with the 55° cone
* the visibility mechanism: full occlusion, edge clipping, behind-the-pupil, RGB-visible-but-no-depth
* the depth-reduction interface and all four candidate methods

**NOT YET VALIDATED:**

* Isaac RGB rendering, materials, lighting
* the Isaac `distance_to_image_plane` annotator
* the real depth-validity pattern — P3's depth is 100 % valid on-target and NaN elsewhere, which
  **no real renderer produces** (no flying pixels, no dropouts, no clipping-range behaviour)
* anti-aliasing / DLSS effects
* **the render-time camera-pose path.** `cam_pose_residual_mm` is written as a **placeholder 0.0**:
  in an analytic renderer the render-time pose *is* the planned pose, so the P0.5 tripwire —
  the defect that cost 17.244 mm / 3.0806° — **cannot fire here at all**
* robot geometry appearing in the image (§6)
* sim visual appearance generally

**Contract §12 tests 1, 4 and 5 remain OPEN.** So yes — **P4 must run a renderer-side
validation/generation test before large-scale training.** The favourable circumstance is that the
geometry is now settled by an independent path, so any disagreement that step surfaces is cleanly
attributable to the renderer rather than to the label chain.

## 8. Target distribution

Confirmed from `manifest.csv`: **`in_command_box = True` in 0 / 500.**

Target positions converted into the ROOT frame through the URDF's `left_base_joint` offset
`(0, 0.15, 0)` — the same 0.15 m as the still-open pre-acquisition prior defect — so the
comparison is frame-legal:

| axis | min | p5 | median | p95 | max | v3 command box | inside this axis alone |
|---|---|---|---|---|---|---|---|
| x | −1.446 | −0.748 | +0.171 | +1.061 | +1.956 | [+0.25, +0.40] | 65 / 500 |
| y | −1.491 | −0.869 | +0.171 | +1.095 | +2.444 | [−0.30, −0.05] | 59 / 500 |
| z | +0.020 | +0.105 | +0.715 | +1.390 | +2.657 | [+0.25, +0.45] | 60 / 500 |
| **all three jointly** | | | | | | | **0 / 500** |

The command box is 0.0075 m³; the sampled cloud's bounding box is 35.306 m³ — the box is
**0.021 %** of it. ~12 % of frames satisfy each axis alone and none satisfy all three, which is
what independence predicts. **The placement distribution is essentially unrelated to the deployed
one.**

* **Acceptable for contract validation?** **Yes.** Label correctness is placement-independent — the
  label is a frame composition — and it was verified across 0.29–2.44 m of range and 1.2°–50.7° of
  bearing, which is *wider* coverage than the deployed box gives.
* **Representative?** **No**, in any sense.
* **Why the v3 / native teacher trajectories matter for the main set:** contract §8 makes
  frozen-v3 rollouts 40 % of it precisely because they supply the postures and placements the
  deployed system actually visits — and they carry the *temporal* structure too. The smoke set's
  regimes are **i.i.d. within an episode**, where a real rollout loses the target in **runs**;
  episode structure exists here only to make the 80/10/10 split integrity checkable. This set
  **demonstrates** the gap; it is not evidence that the teacher source can be skipped.

## 9. The three axes, kept separate

| axis | classification | basis |
|---|---|---|
| **A. Renderer realism** | **GOOD FOR P3 VALIDATION** (not good enough for P4) | flat single-value background; zero depth-validity artefacts; no AA, no lighting; contract tests 1/4/5 open; `cam_pose_residual_mm` a placeholder |
| **B. Robot / camera visual context** | **NEEDS P4 WORK** | 0 % self-geometry against a measured **6.4 %** near-field static wedge in the real Isaac view; the housing decision is inherited from a measurement rather than chosen for training |
| **C. Target / search distribution** | **NEEDS P4 WORK** | 0/500 in the command box; box is 0.021 % of the sampled volume; regimes i.i.d. within episode; every occluded-HIDDEN frame sits at `visible_fraction` **exactly 0**, so no near-threshold occlusion exists anywhere in the set |

**The smoke set is a verified geometry dataset, not a perception-learning dataset.** It does
exactly what it was built for, and nothing beyond that.

## 10. FROZEN / PROVISIONAL / OPEN

| item | status | note |
|---|---|---|
| **154×112** | **FROZEN** | P2's measured optimum, reproduced independently |
| **`point_cam_star` authoritative, `(u*,v*,z*)` derived** | **FROZEN** | proven on 35 frames where the centre is physically hidden (§4) |
| **pixel-centre `i + 0.5`** | **FROZEN** | mean du/dv +0.006 / −0.003 px; pinned in five sites |
| **visibility / regime mechanism** — rectangular frustum, mask coverage, HIDDEN weight exactly 0, NaN loss accessor | **FROZEN** | boundary cases and the 55°-cone disagreement asserted |
| **depth reduction as a swappable interface, no `KAPPA`** | **FROZEN** | the *interface*, not the default |
| **episode-level 80/10/10 split** | **FROZEN** | verified: no episode spans two splits |
| `max(0.20 × r_mask, 1.0 px)` core radius | **PROVISIONAL** | wins by 28 % on p95, but on a **noiseless** renderer; O6 unmeasured |
| sphere target r = 0.025 m | **PROVISIONAL** | O3 unresolved; acceptable here only because no label passes through the image |
| **green-sphere occluder** | **PROVISIONAL** | produces correct PARTIAL labels, but is colour-disjoint from the target and is therefore not a distractor in any learning sense |
| τ_lo = 0.10, τ_hi = 0.90 | **PROVISIONAL** | smoke-only; no occlusion sweep exists |
| **analytic renderer** | **PROVISIONAL — do not carry to the main set** | §7 |
| **visible wrist / camera housing** | **OPEN** | currently absent; the P2 hide was a measurement decision and must be re-made for training |
| **renderer choice for the main set** | **OPEN** | must be Isaac, and must be validated first |
| **target / search distribution** | **OPEN** | the teacher-rollout source (contract §8 #1) has not been exercised |
| **target identity encoding** — colour vs semantic mask | **OPEN** | nothing stored encodes identity except colour |
| **near-threshold occlusion coverage** | **OPEN** | all 59 occluded-HIDDEN frames are exactly `visible_fraction = 0`, so "0/125 false positives" is trivially true rather than measured |
| confidence head | **OPEN — deferred** | contract §11 stands; `visible_fraction` and `regime` are stored, so adding it later is a training change, not a regeneration |

## 11. Recommendation — minimum required next step

**Do NOT proceed directly to P4 main dataset generation.** One preparation step is required, and it
is a **renderer** step, not a label step: the label contract is validated and should be inherited
unchanged.

> **Minimum step, and only this.** Generate a ~500-frame replication of the P3 smoke set **through
> the Isaac path** — same label generator, same 154×112 intrinsics, same regime mechanism, real
> scene (ground, lighting, the full robot), with the **ZED-housing visibility decision re-made
> explicitly for training** rather than inherited from P2's measurement — and re-run the same six
> pre-registered gates **plus** the estimator-matched cross-check against P2's numbers
> (`HANDOFF_P3_label_generator` §2.1).

That single step closes contract tests 1, 4 and 5; exercises the real depth-validity pattern and
the render-time pose recomposition; gives the first measurement of how much self-geometry the
training view actually contains; and produces the render path the main set needs. Because the
geometry is already established by an independent path, anything it surfaces is attributable to
the renderer alone.

**Deliberately NOT in the minimum step**, so it stays minimal:

* the target-distribution fix — contract §8's teacher / sweep / random sources already specify it,
  and it is a sampling choice at main-generation time, not a validation blocker;
* the colour-shortcut fix — a main-set design decision (same-colour distractors, or storing the
  semantic mask). Worth noting only that **if the Isaac step is being run anyway, adding one
  same-colour distractor would test it at near-zero marginal cost.**

---

### Reproducing the measurements in this audit

All figures come from read-only inspection of `p3_results/smoke/` and `p05_results/frames/`; no
script in the repo was added or changed for it. The P2 frame numbers undo the saved PNGs' ×4
nearest-neighbour upscale (`a[::4,::4][:112,:154]`) before counting. Tests referenced:
`env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101 -q --ignore=src/isaac_so_arm101/perception/live_detect_test.py`
→ 351 passed, unchanged by this audit.
