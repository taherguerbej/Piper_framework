# Camera stack — status review, 2026-08-18

**What this is.** A review of the camera/perception workstream: what the pipeline actually
does with RGB-D, what is genuinely closed, and where a circulating status summary is more
optimistic than the repo supports. Every claim below is cited to `file:line`; where I could
not find evidence, this document says so rather than filling the gap.

**Scope note.** Nothing here touched hardware. The findings are from reading code and the
existing record. One code change was made this session and it is described in §7.

---

## 0. The one-paragraph verdict

The framing that the camera is no longer the thing being debugged — that the sensing chain
works and the missing piece is the real-world extrinsic — is **broadly right and worth
adopting**. The six-layer decomposition (hardware → transport → intrinsics → extrinsics →
RGB-D-to-3D → 3D-to-policy) is the correct way to cut the problem. But **three green checks
do not survive contact with the repo**, and one of them reorders the plan: the intrinsics
layer is not validated, and its last recorded state was a **5.8% focal-length error** that
would contaminate hand-eye if run before it is settled.

---

## 1. What the RGB-D pipeline actually does

### 1.1 The fact that reframes everything

**The trained policy has never consumed a pixel.** What `dual_piper_reach_est_v3` sees is
`estimated_target_position` (`src/isaac_so_arm101/training/mdp/dual_piper_teacher_obs.py:126`),
an *analytic* perception model, not a perception pipeline:

```
true target position (from the command term)
  + per-episode constant bias ~ U(-0.01, 0.01) m per axis
  + per-step Gaussian noise  ~ N(0, 0.01 m), applied only while visible
  gated by a 55 deg FOV cone about the optical +Z axis
  + 1-step observation delay
```

No image, no depth, no ArUco anywhere in the training loop. The camera enters training
purely as *geometry*: where the optical frame is, and whether the target falls inside its
cone.

The same constant `ZED_OPTICAL_OFFSET_POS/QUAT` drives three things at once — the pointing
reward (`dual_piper_teacher_env_cfg.py:252-262`, weight 0.15, `half_fov_deg=55.0`), the
estimator's `visible` flag, and the `left_camera_frame_pose` observation. A claim about one
is a claim about all three.

**Consequence:** the RGB-D stack is not "how the policy sees". It is the component that must
*reproduce the analytic estimate's behaviour from real sensor data* at deploy time. That is
why `perception/estimator.py` mirrors the sim's staleness semantics term for term, and why
it deliberately does not filter.

### 1.2 The deployed chain, end to end

```
ZED wrapper (Jetson, ROS2 Humble)
  /zed/zed_node/rgb/image_rect_color    -> bgra8/rgba8/bgr8 -> BGR uint8
  /zed/zed_node/depth/depth_registered  -> 32FC1, METRES
  /zed/zed_node/rgb/camera_info         -> K (3x3), D
        |
        +-- detector.detect_marker()     ArUco DICT_4X4_50, CORNER_REFINE_SUBPIX
        |     4 corners -> solvePnP(SOLVEPNP_IPPE_SQUARE)      detector.py:89
        |     -> T_cam_marker, center_px (corner mean, :99), reprojection_error_px
        |
        +-- TargetEstimator.update(rgb, depth, joint_pos)
              T_base_link6   = fk.left_base_to_link6(q)         <- piper_sdk, can0
              T_base_optical = T_base_link6 @ T_link6_optical()  estimator.py:93
```

From there, **two independent routes to the same number**:

| route | mechanism | where scale comes from | code |
|---|---|---|---|
| **(a) depth** | `backproject(u, v, z, K)` -> optical frame -> `T_base_optical` | the depth sensor | `estimator.py:101-104`, `geometry.py:201` |
| **(b) PnP** | `T_cam_marker[:3,3]` -> `T_base_optical` | `marker_size_m`, a tape measurement | `estimator.py:95` |

Depth wins whenever the pixel is finite and positive; PnP is the fallback
(`estimator.py:110` / `:113`). Because the two routes get their scale from physically
different sources, their difference is a genuine independent check —
`disagreement_m` is computed at `estimator.py:108`. **See §3: it is never acted on.**

### 1.3 Frame and unit conventions

- **Optical frame**: ROS convention, +Z out of the lens, +X right, +Y down. This is what
  `backproject()` returns and what `T_cam_marker` is expressed in (`geometry.py:1-16`).
- **Quaternions**: always `(w, x, y, z)`, matching IsaacLab.
- **Base frame**: the LEFT Piper's own base (`left_base_link`), the same FK root the sim
  env uses. This is the frame the estimator reports in.
- **Mount constant**: `LEFT_LINK6_TO_OPTICAL_POS = (-0.08374, 0.00111, 0.035)`,
  `QUAT_WXYZ = (0.92388, 0, 0, -0.38268)`. Note the **negative X** —
  `Perception_Framework_Design.md:48` still records `+0.08374`, which is stale; `geometry.py`
  documents the discrepancy and the repo value wins.
- **Depth type**: the sim camera requests `distance_to_image_plane` (perpendicular Z), *not*
  `distance_to_camera` (ray length), specifically to match what the ZED publishes
  (`dual_piper_vision_env_cfg.py:250-253`). Getting this wrong biases every off-axis pixel
  outward by `1/cos(theta)`.

### 1.4 How the estimate is treated

Three regimes, identical to sim by design:

| condition | output | staleness |
|---|---|---|
| fresh detection | new point | 0 |
| miss, after first acquisition | hold last valid point | += 1 |
| miss, before any acquisition | constant prior `(0.325, -0.175, 0.35)` base frame | pinned at cap 30 |

Two deliberate divergences from sim, both documented in `estimator.py`'s module docstring:

1. **No temporal filtering at all** — no EMA, no Kalman. The policy already learned to
   filter a noisy, occasionally-stale estimate; smoothing here would hand it noise
   characteristics it never trained against.
2. **No 1-step delay.** The sim's delay exists only to keep the observation manager's
   read-after-write ordering causal within one `env.step()`. It is a training-loop artifact,
   not a property of perception, so a live driver reports its freshest number immediately.

### 1.5 Where pixels are actually rendered — three renderers, three resolutions

| stack | resolution | depth | purpose |
|---|---|---|---|
| Isaac `TiledCamera` (v4a vision env) | **98x70** (DINOv2 patch-divisible: 14*7, 14*5) | `distance_to_image_plane` | data collection for a future perception student; **neither image nor target sphere enters the 51D obs** |
| `scripts/analysis/static_depth_test.py`, `target_pose_from_camera.py` | 320x240 | same | verification at the sensor's working resolution |
| PyBullet `ZedCamera` (`oscbf/dual_arm/zed_render.py`) | 384x240, HFOV 110 deg | linearised GL z-buffer `(far*near)/(far-(far-near)*z)` | oscbf deploy-side renderer |
| real ZED X | see §2 | 32FC1 metres | the actual sensor |

`target_pose_from_camera.py` exercises the same geometry helpers through a **different front
end**: colour mask -> blob centroid -> *median* depth over the blob -> plus one radius along
the ray to reach the sphere centre rather than its near surface. That radius correction
matters — skipping it biases every estimate 30 mm toward the camera. It remains a
self-consistency test: the same transform renders and recovers, so the loop closes for any
mount.

---

## 2. Layer-by-layer status, corrected

| layer | claimed | actual | note |
|---|---|---|---|
| ZED hardware / GMSL2 / transport | OK | **OK** | no dispute |
| RGB stream + ArUco detection | OK | **OK** | exercised live 2026-07-09 |
| Depth stream | OK | **OK** | depth route was the *correct* one on 07-09 |
| **Intrinsics** | OK | **OPEN — see §3.1** | last recorded state: `fx` low by 5.8% |
| Sim camera render / projection / depth | OK | **OK** | strongest result in the stack |
| Sim RGB-D backprojection -> base frame | OK | **OK, but self-consistent only** | proves arithmetic, not the mount |
| **ROS2 detector/estimator nodes** | OK | **STUB — see §3.3** | both self-labelled UNTESTED |
| Real extrinsics (hand-eye) | pending | **pending** | agreed; never run, no `.npz` |
| Perception student | not started | **not started** | agreed |
| Full vision -> policy -> robot | not started | **not started** | agreed |

---

## 3. Findings, ranked by consequence

### 3.1 Intrinsics are not validated — last recorded state is a 5.8% focal-length error

`oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115` is the only live-rig record of
the real `K` I can find anywhere, and it documents an **open, unresolved defect**:

```
published camera_info : fx = fy = 183.23, cx = 240.9, cy = 139.4   -> a 480x270 image
physics-implied       : fx ~= 193.8            (~775 at 1920-wide)
ratio                 : 1.058
live symptom          : PnP 0.695 m  vs  depth/tape 0.735 m   -> 4 cm at 0.73 m
```

The analysis concluded the SDK's *internal* focal length is correct (which is why depth was
right) and the error lives in the grab-calibration -> published-`camera_info` path — most
likely a stale factory-calibration entry for the configured mode. The document ends with a
six-step Jetson inspection checklist (`:122-130`).

**I can find no record of that checklist being run**, and no document anywhere in either
repo mentioning 960x540, a bandwidth comparison, or a resolution trade study.

Why this outranks hand-eye in priority:

1. **4 cm at 0.73 m is double the entire error budget.** The contract is
   `|bias| <= 2 cm/axis` (`Perception_Framework_Design.md:14`, `:75`), with intrinsics
   budgeted at `<= 0.2 cm` (`:59`). This is a *scale* error, so it grows linearly with
   distance — worse everywhere the target actually is.
2. **It contaminates hand-eye directly.** AX=XB consumes `T_cam_marker` from PnP. A 5.8%
   `fx` error scales every marker translation along its viewing ray by ~0.945. A per-ray
   scaling is **not a rigid transform**, so it cannot be absorbed into `T_link6_cam`; it
   biases the solved translation and inflates the residual. The result would then be banked
   as "the measured truth that overrides sim".
3. **Changing publish resolution does not fix it.** The SDK rescales `K` with the publish
   resolution, so if the defect is a calibration-entry problem the *ratio* survives
   480x270 -> 960x540 unchanged (`fx` would read ~366.5 where physics wants ~387.5). A
   resolution change removes the number from the report without removing the defect.
4. **It degrades the depth route too, off-axis.** `backproject` computes
   `x = (u-cx)/fx * z`, so an `fx` error is zero on-axis and grows toward the frame edge.
   At 480 px wide and 0.73 m, a 5.8% error is ~5 cm of lateral bias at the image edge.

**The fair caveat, and it cuts the optimistic way.** A claimed 0.4–0.6 cm PnP/depth
agreement, *if measured on the real rig after 2026-07-09*, would itself be strong evidence
the defect is gone — route disagreement is precisely the `fx` symptom. But the only
agreement figure of that class in the record is from the **offline synthetic** run in the
same document (`routes diff=0.2 cm`, rendered marker, no ZED involved,
`CLAUDE_CODE_TERMINAL_2026-07-09.md:51`), sitting a few paragraphs above the 4 cm live
figure. Conflating the two is an easy mistake to make from a summary. **Resolve which
measurement those numbers came from before marking this layer green.**

**Cheapest possible resolution:** `live_detect_test.py` already prints the diagnostic
(`:113-125`):

```
[intrinsics] image=WxH camera_info=WxH | marker side=NN.Npx | implied_fx=NNN.N (Z=0.NNN m) vs camera_info fx=NNN.NN
```

Run it at 2–3 distances. A **stable** ratio ~1.058 confirms a pure scale error and hands you
the exact override factor. A ratio that **drifts with distance** means the problem is
elsewhere (marker size, depth alignment). Roughly half an hour, and it decides whether
hand-eye will be measuring the mount or the mount plus a lens.

### 3.2 The cross-check that would catch §3.1 automatically is specified but not implemented

`Perception_Framework_Design.md:44-46` is explicit:

> Two 3D routes, use both for cross-check: (a) pixel + ZED depth back-projection, (b) ArUco
> PnP pose (scale from known marker size). **Disagreement > 1 cm => depth bias or intrinsics
> issue.**

`estimator.py:108` computes `disagreement_m` and **nothing ever compares it to anything.**
It rides along in the `Estimate` dataclass and is discarded.

On 2026-07-09 that gate would have fired at 4 cm on the first live frame. This is not a
nice-to-have — it is a line of the contract that never got built, and it is the standing
alarm for an entire fault class: mis-measured `marker_size_m` (biases PnP only), a bad depth
pixel (biases depth only), a wrong mount (biases both together), and intrinsics drift.

### 3.3 "ROS2 camera pipeline" is two files that say STUB, UNTESTED

Both `perception/ros/detector_node.py` and `perception/ros/estimator_node.py` open with:

> *"STUB, UNTESTED ... Never exercised against a real ROS2 graph or real topics — written to
> the expected message shapes, not verified against them. Wire up + test before trusting it
> on hardware."*

Neither is registered as a ROS2 entry point; both docstrings say the topic names and types
are "a best guess at the eventual interface, not a contract". P1.2 and P1.3 of the work plan
(`Perception_Framework_Design.md:85-86`) are therefore **not done**.

What *has* touched a real graph is `perception/live_detect_test.py` (2026-07-09) and
`scripts/hw/camera_source.py` — and per the bring-up record, `camera_source.py` has still
never been confirmed against the running wrapper.

### 3.4 The depth route reads a single pixel

`estimator.py:101` is `z = float(depth[round(v), round(u)])` at the marker centroid, guarded
only by a bounds check and `z > 0`. No median, no neighbourhood, no fallback to nearby valid
pixels.

On a real ZED, the centre of a flat matte fiducial is exactly where stereo depth tends to be
invalid or noisy — low texture in the marker's white interior. One bad pixel silently becomes
the estimate. Note that the sim-side script already knows better: `target_pose_from_camera.py`
takes a **median over the detected blob** precisely because edge pixels are unreliable.

### 3.5 v4a's root cause is open, not identified

`V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md:111` — *"Two candidate explanations, not yet
distinguished"*.

What **is** confirmed is the symptom chain (`:78-81`): the left arm never learned to point
(`Episode_Reward/left_camera_pointing` peaked at **0.016** vs v3's **0.11**), so
`Metrics/reach_est/stale_fraction` sat at **87–93%** the whole run, so there was no coherent
gradient to climb.

What is **explicitly exonerated** (`:101-103`):

> `Metrics/v4a/frac_steps_over_015_rad_s` was **0.0000 for all 1500 iterations** — the
> delta-action clamp held perfectly and stayed deployment-legal the entire run. **The bug is
> not in the action space**, the envelope penalty, the velocity penalty, or anything else
> v4a's spec covers.

The two undistinguished candidates are (1) a silent porting bug in the pointing reward's
weight or shape during the port into `DualPiperDeltaV4aEnvCfg`, and (2) pointing being
physically unreachable inside an episode under the 0.15 rad/s cap.

Summarising this as "the failure was insufficient useful movement/exploration in the new
delta-action setup" promotes candidate 2 to a finding **and** contradicts the doc's explicit
exoneration of the action space. Candidate 1 is a ten-minute code read and has still not been
done.

### 3.6 The camera runs at 10 Hz; the contract's floor is 15 Hz

`Perception_Framework_Design.md:17`:

> Rate: `>= policy rate / 2` acceptable; target **15–30 Hz**.

The policy runs at **30 Hz** (`dual_piper_teacher_env_cfg.py:312-316`: `sim.dt = 1/60`,
`decimation = 2`). A 10 Hz camera is **one third of policy rate**, i.e. below the contract's
own floor.

This is worth separating from the static case. For a hand-eye capture — arm stationary,
marker stationary — rate is irrelevant. For the closed loop it may bind harder than the 2.5
deg mount uncertainty: the reported 2–4 cm PnP/depth disagreement under fast motion **is**
the rate/latency budget showing itself, on a camera bolted to the moving arm. A status
summary that files transport as "settled" and motion disagreement as "sync" is describing the
same unresolved item twice and closing it once.

### 3.7 Nothing consumes a hand-eye result

`estimator.py:93` hardcodes `T_base_link6 @ geometry.T_link6_optical()`. There is no code
path that loads a measured extrinsic from anywhere.

The plan reads `hand-eye -> calibrated T_link6_cam -> bench validation -> student`, but the
arrow out of `calibrated T_link6_cam` does not exist. This is consistent with the standing
rule — and the rule is right — that hand-eye's output goes to the **estimator's runtime TF
only** and must never be written back into `geometry.py::T_link6_optical` or
`ZED_OPTICAL_OFFSET_*`, because the policy has to keep seeing the frame it trained against.
But that runtime TF is currently a concept, not a code path.

As of this session the result at least survives the session (§7). It still has nowhere to go.

---

## 4. What is genuinely closed, and should stay closed

These should not be reopened:

- **The camera-constant question.** `ZED_OPTICAL_OFFSET_POS/QUAT` is the physically real
  frame; the pre-2026-08-14 URDF chain was the thing 90 deg off. Settled by three
  independent pieces of physical evidence (60 mm tape measurement — post-fix predicts
  58.4 mm, pre-fix 42.4 mm; the 08-14 GUI view; the 08-17 render showing the gripper
  bottom-right in both RGB and depth). Do **not** "fix" the reward to match the old chain.
- **The URDF mount fix**, applied 2026-08-14 to all three URDFs. The corrected chain now
  reproduces the training constant to **0.0026 mm / 0.00035 deg**.
- **The sim render pipeline.** `static_depth_test.py` proves the renderer keys off the PhysX
  composition rather than the stale `Camera.data.pos_w` / USD prim transform (which disagree
  by 344.6 mm / 78.4 deg — never place anything through them).
- **The sim RGB-D arithmetic.** Pixel + depth -> backproject -> `T_link6_optical` -> FK ->
  base frame recovers targets to single-digit mm. But see the caveat below.

**The caveat that must travel with the last two.** These are self-consistency tests: the same
transform renders the scene and recovers the point, so the loop closes for *any* mount. The
measured blind spot is **~2.5 deg** (`static_depth_test.py --place-mount nudge`: gates fire at
5 deg, stay silent at 2 deg). At working distances that is:

| standoff | 2.5 deg lateral error |
|---|---|
| 0.30 m | ~13 mm |
| 0.50 m | ~22 mm |
| 0.75 m | ~33 mm |

i.e. the mount uncertainty alone can consume or exceed the entire 2 cm budget. Hand-eye is
the only thing that closes it — which is why the strategic conclusion (hand-eye is the next
*camera* milestone) is correct even though its prerequisites are not what the summary says.

---

## 5. Prerequisites before a live hand-eye session

In addition to §3.1, the previously recorded prerequisite still stands:

**Joint-feedback integrity.** There is an open bug where `reset_arm()` leaves Piper joint
feedback all-zero or frozen at a constant post-reset pose. `is_arm_still` cannot see it — a
frozen encoder satisfies "did not move" *maximally*, so the failure mode is indistinguishable
from an ideal sample. Guards now in place (`collect_handeye.py`):

- reject an all-zero `q` outright
- reject a `q` identical to any already-accepted sample
- persist raw per-sample `q` into the output so a bad session is diagnosable afterwards

`calibration.pose_set_quality` is a partial backstop (it demands >= 60 deg max pairwise
rotation, so a *total* freeze fails loudly), but **partial** corruption — some joints live,
some stale — yields plausible diversity and a confidently wrong `T_link6_cam`.

**Also unresolved and cheap to decide:** single `DICT_4X4_50` marker vs ChArUco. Standard
hand-eye practice leans ChArUco for corner count and robustness to partial occlusion;
rotational accuracy is the plausible place a single marker shows up as a limit.

---

## 6. Recommended ordering

The strategic sequence (hand-eye -> bench validation -> student) is right. Three steps belong
in front of it, and two of them are offline:

1. **Settle intrinsics.** Run `live_detect_test.py` at 2–3 distances and read the
   `implied_fx` line. Decides whether hand-eye measures a mount or a mount plus a lens.
   *(Jetson, ~30 min.)*
2. **Wire the 1 cm disagreement gate** into `estimator.py`. It is half-written already
   (`disagreement_m` exists), it is in the contract, and it is the standing alarm for the
   whole fault class. *(Offline, small.)*
3. **Build the estimator's runtime-TF path** so a measured `T_link6_cam` has somewhere to
   land. *(Offline, small.)*
4. Then hand-eye, then bench validation against the acceptance spec
   (`|bias| <= 2 cm/axis`, `sigma <= 3 cm`, `detection >= 90%`).

Worth doing alongside, independent of the camera: **read the pointing reward's weight and
shape in `DualPiperDeltaV4aEnvCfg` and compare to v3.** It is candidate 1 of the v4a failure,
it is a ten-minute code read, and it has been open since 2026-08-06.

Two robustness items that no amount of extrinsic calibration fixes, worth folding into step
2: the single-pixel depth read (§3.4), and confirming that `camera_info`'s `D` is zeros on
the rectified topic — `camera_source.py` subscribes `image_rect_color` but passes `D` into
`solvePnP`, which would double-correct if the wrapper publishes non-zero distortion on a
rectified stream. Almost certainly zeros, but it is a five-second check on the day rather
than an assumption to carry.

---

## 7. Changed this session (2026-08-18)

`scripts/hw/collect_handeye.py` only. The solved `T_link6_cam` used to be **printed and
discarded** — a whole rig session's headline number would have survived only in terminal
scrollback.

- **`save_session()`** writes samples *and* result into one `.npz` (schema v1), atomically
  via temp file + `os.replace`. Keys include `T_link6_cam`, `chosen_method`,
  `T_link6_cam_per_method`, `usable`/`usable_note`, pose-set quality, `nearer_preflip`, the
  full `report` text verbatim, and capture/solve provenance kept **separate** so a re-solve
  does not stamp today's environment onto an older capture.
- **`run_live` now writes twice** — samples before the solve, solve merged in after. A
  solve-side crash costs a `--solve-from`, never the capture.
- **`--solve-from <npz>`** re-solves offline (no ROS, no `piper_sdk`, no hardware);
  `--out` redirects, `--no-write` prints only.
- **`assess_result()`** stores a `usable` verdict beside the transform. False when the
  pre-flip negative control trips, the pose set is under-conditioned, or the methods
  disagree by > 2.5 deg / > 10 mm. The 2.5 deg threshold is deliberate: it is the bound the
  sim depth test already gives for free, so a solve whose own methods disagree by more than
  that cannot improve on what is already known. **It is a consistency verdict, never an
  accuracy claim** — three methods can agree and be wrong together.
- **`validate_q_series()`** re-runs the joint-feedback guards over a whole recorded `q`
  series, for files that predate the guards.
- `CHOSEN_METHOD = "park"` and the thresholds are module constants, **not CLI flags** — a
  gate you can widen from the command line on a disappointing rig day is not a gate.

Verified: dry run passes with a new persistence round-trip block (12 samples bit-exact,
re-solve reproduces every method to <1e-12, malformed files rejected); `--solve-from`
reproduces the live solve exactly; rotation-poor and frozen-`q` captures both correctly
report `NOT USABLE`; perception suite still **23/23**. Nothing committed.

**Still missing from that work:** pytest coverage for the new functions (proven by
`--dry-run` only; the suite count is unchanged at 23), and §3.7 — the consumer.

---

## 8. Evidence index

| claim | source |
|---|---|
| policy sees an analytic estimate, not pixels | `training/mdp/dual_piper_teacher_obs.py:126` |
| pointing reward weight 0.15, half-FOV 55 deg | `training/dual_piper_teacher_env_cfg.py:252-262` |
| policy rate 30 Hz | `training/dual_piper_teacher_env_cfg.py:312-316` |
| PnP via `SOLVEPNP_IPPE_SQUARE`; centre = corner mean | `perception/detector.py:89`, `:99` |
| single-pixel depth read | `perception/estimator.py:101` |
| `disagreement_m` computed and unused | `perception/estimator.py:108` |
| mount constant hardcoded in the estimator | `perception/estimator.py:93` |
| staleness cap 30; prior `(0.325,-0.175,0.35)` | `perception/estimator.py:46`, `:53` |
| pinhole backprojection | `perception/geometry.py:201` |
| mount constant, negative X | `perception/geometry.py` (`LEFT_LINK6_TO_OPTICAL_POS`) |
| bias <= 2 cm; detection >= 90%; rate 15–30 Hz | `training/Perception_Framework_Design.md:14`, `:16`, `:17`, `:75` |
| "disagreement > 1 cm => depth bias or intrinsics issue" | `training/Perception_Framework_Design.md:44-45` |
| intrinsics budgeted at <= 0.2 cm | `training/Perception_Framework_Design.md:59` |
| stale `+0.08374` in the design doc | `training/Perception_Framework_Design.md:48` |
| live `K` defect, 5.8% ratio, 4 cm PnP-vs-depth | `oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115` |
| Jetson inspection checklist, never run | `oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md:122-130` |
| synthetic `routes diff=0.2 cm` (not a rig measurement) | `oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md:51` |
| ROS nodes self-labelled STUB/UNTESTED | `perception/ros/detector_node.py:1-6`, `estimator_node.py:1-8` |
| v4a symptom chain (pointing 0.016; stale 87–93%) | `V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md:78-81` |
| action space explicitly exonerated | `V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md:101-103` |
| two candidate causes, undistinguished | `V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md:111` |
| ~2.5 deg blind spot, measured | `HANDOFF_depth_test_2026-08-17.md` section 2 |
| sim camera 98x70; `distance_to_image_plane` | `training/dual_piper_vision_env_cfg.py:88-89`, `:250-253` |
| no `.npz` calibration output exists anywhere | filesystem search, 2026-08-18 |
