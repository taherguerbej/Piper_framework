# STEP 10 — the "5.8% fx defect" is CLOSED, and HALF_FOV_DEG names two different things

**Read this line first:** the ZED `fx` discrepancy that has gated hand-eye and coloured every
FOV number since 2026-07-09 was **already resolved on 2026-07-15**. The resolving document
lives in a **different repository**, so nothing in `isaac_so_arm101` ever saw it. The
published `camera_info` is trustworthy: **`fx = fy = 183.23, cx = 240.9, cy = 139.4` at
480x270**, giving **`half_fov = 52.6398 deg`**.

**Nothing was applied.** Part 3 was deliberately held, because grep showed `HALF_FOV_DEG` is
**two different quantities sharing one name**, and moving them together would silently
redefine the reward `v5-S`'s `model_399` was trained against. The site map is in §4 so the
next task is mechanical.

**Scope:** reading and reconciliation only. No GPU, no Isaac launch, no edit to any source
file. Offline suite re-run to record the unchanged baseline: **351 passed**.

---

## 1. The two threads, quoted

### Thread 1 — 2026-07-09 (the defect)

`oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115`:

```
published camera_info : fx = fy = 183.23, cx 240.9, cy 139.4  -> a 480x270 image
physics-implied       : fx ~ 193.8  (~775 at 1920-wide)
ratio                 : 1.058
live symptom          : PnP 0.695 m vs depth/tape 0.735 m  -> 4 cm at 0.73 m
```

Diagnosed as a probable stale factory-calibration entry for the configured mode; depth was
correct, so the error was placed in the grab-calibration -> published-`camera_info` path. A
six-step Jetson checklist was written (`:122-130`) and **there is no record of it being run**.

### Thread 2 — 2026-07-15 (the resolution)

`/mnt/data/Dual_arm_deployment/HANDOFF_sim2real_deployment.md:20-23`, under a section headed
**"1. Hardware & connection state (verified live)"**:

> "**Locked config: grab HD1080, `pub_resolution: CUSTOM`, `pub_downscale_factor: 2.0` ->
> 960x540, fx~366.** Validated: reproj 0.07-0.17 px, PnP/depth agreement 0.4-0.6 cm, ~10 Hz
> publish, ~20 MB/s. **camera_info K is trustworthy (implied-fx residual proved to be
> diagnostic noise — sign flips across modes).**"

---

## 2. Thread 2 supersedes thread 1 — and thread 1 supplies the reason

It is the **same question**, not a lookalike: same ZED X, same published-vs-implied `fx`, same
rig, six days later, with better instruments. `fx ~ 366` @ 960x540 is exactly `183.23 x 2`, so
both threads describe **one consistent calibration** — they differ only in publish downscale
(4.0 vs 2.0).

Three independent grounds, two of which come from inside thread 1 itself:

1. **Thread 1 pre-registered the discriminator, and it failed.** The 07-09 document argued
   that a real calibration-entry error *must* survive a publish-resolution change unchanged —
   *"the SDK rescales `K` with the publish resolution, so ... the ratio survives 480x270 ->
   960x540"* (`:187-190`), and it explicitly warned that a resolution change *"removes the
   number from the report without removing the defect."* It did not survive. It **flipped
   sign**. A genuine per-ray scale error in the calibration entry cannot do that. **That is
   thread 1's own prediction failing on its own terms**, which is the strongest possible form
   of this evidence.
2. **Thread 1 disclaimed its own instrument.** `implied_fx = side_px * Z_depth / marker_size`
   is described there as *"a detector of scale-factor errors, **not a calibrator**"*, and its
   synthetic self-check printed **`implied_fx=649.1` against a known-true `fx=600.00`** — an
   **+8.2% overread**, attributed to a marker that is off-centre (euclidean distance exceeds
   `z`) and tilted. **The real rig's +5.8% is SMALLER than the tool's own documented bias on
   a camera whose intrinsics were known to be correct.**
3. **Thread 2 used direct diagnostics rather than a back-derived focal length** —
   reprojection residual **0.07-0.17 px** and PnP/depth agreement **0.4-0.6 cm**, against
   thread 1's 4 cm at 0.73 m. Same measurement class, 7x better, later, at 2x the pixels.

### The conflation trap, checked and cleared

`camera-intrinsics-open-defect` (memory) warned that any "PnP/depth agree to 0.4-0.6 cm on
the rig" claim needed provenance checking, because the 07-09 document contains an *offline
synthetic* run printing `routes diff=0.2 cm` a few paragraphs above the 4 cm live figure.
**Checked: the 0.4-0.6 cm figure is thread 2's, at 960x540, under a "verified live" section
heading — not the synthetic run.** The trap does not apply.

---

## 3. Authoritative values

> **`fx = fy = 183.23`, `cx = 240.9`, `cy = 139.4`, at 480x270.**
> The published `camera_info` is trustworthy. **No `focal_scale` override is warranted.**

**Hand-eye is NOT gated on this.** `CAMERA_STATUS_REVIEW_2026-08-18.md:381` framed the
intrinsics measurement as the thing that *"decides whether hand-eye measures a mount or a
mount plus a lens"*, and `HARDWARE_READINESS_AUDIT_2026-08-18.md:235` called
`implied_fx / camera_info fx` the **"first hardware-dependent unknown"**. Both are now
answered. The `~30 min, ZED only` intrinsics session those documents scheduled **does not
need to happen**.

### Derived, and it reproduces prior work exactly

```
half_fov = atan((480/2) / 183.23) = atan(1.309829) = 52.639774 deg
```

| quantity | value | note |
|---|---|---|
| **horizontal half-FOV** | **52.6398 deg -> write `52.640`** | reproduces `p4_validation/T2_fov.txt` and Step 6 to < 5e-4 |
| round-trip check | `52.640 -> fx = 183.2285` | 0.0015 px from 183.23 |
| vertical half (image-centre) | 36.382 deg | the convention `labels.vertical_half_fov_deg` uses |
| vertical, asymmetric | 37.264 down / 35.480 up | from `cy = 139.4`, +4.4 px below centre |
| sim focal at 20.955 mm aperture | **7.336424 -> 7.999069 cm** | if the camera sites move |

**Every 52.640 / 36.38 number in Steps 6-9 was already computed from the correct `fx`.** The
reconciliation confirms them rather than moving them; what changes is only that they are no
longer carrying an "open defect" caveat.

---

## 4. WHY PART 3 WAS HELD — `HALF_FOV_DEG` is two quantities

The task named three sites and said not to assume it was only three. Grep found **11**, and
they split into two meanings that happen to be equal at `55.0` today:

### (A) The camera's optical half-field — what `atan((W/2)/fx)` measures

| site | role |
|---|---|
| `perception/labels.py:74` | feeds `default_intrinsics()` -> the dataset's `K` |
| `scripts/analysis/p05_resolution_sweep.py:241` | the P0.5 measurement camera |
| `training/dual_piper_vision_env_cfg.py:99` | `_focal_length_for_half_fov(55.0, ...)` -> the spawned sim camera |

**These are what Part 1/2 corrects.** They should take `52.640`.

### (B) A circular policy visibility cone — a reward and gate threshold

| site | role |
|---|---|
| `training/mdp/dual_piper_v5s_obs.py:71` | **the headline trackability gate** |
| `training/dual_piper_v5s_env_cfg.py:249` | `left_camera_pointing` reward param |
| `training/dual_piper_v5r_env_cfg.py:141` | same |
| `training/dual_piper_teacher_env_cfg.py:170, :260` | same (two sites) |
| `training/mdp/dual_piper_teacher_obs.py:239, :372` | function defaults |

`dual_piper_v5s_obs.py:71` documents itself as *"The visibility definition, unchanged from v3
... The headline gate counts a step as trackable iff `cos_angle > cos(HALF_FOV_DEG)`."*
**`model_399` was trained with this reward**, and `v5-S`'s adopted standard — static in-view
**0.7786**, overall **1.0379** (`HANDOFF_stage3h_v5s_standard_2026-08-29.md`) — is *defined*
against the 55 deg cone. Moving it makes those numbers incomparable.

Immediately below that constant, the same file records the real ZED's rectangle as **"for
logging beside the circular cone — never for reward and never for the gate"**, with the
measured consequence that **only 75% of the solid angle inside the 55 deg cone is actually
inside the real image** (Monte Carlo, 200k samples). That is a deliberate prior decision.

### The coupling that makes this unavoidable

* `perception/tests/test_labels.py:70-71` asserts `labels.HALF_FOV_DEG ==
  v5s_obs.HALF_FOV_DEG == sweep.HALF_FOV_DEG` — **one site from (A) pinned to one from (B)**.
* `contract/tests/test_stage0_contract.py:777` asserts the teacher env cfg's two
  `half_fov_deg` dict entries are `[55.0, 55.0]`.
* `perception/tests/test_p05_resolution_geometry.py:43,:175` mirrors the literal and asserts
  the string `"HALF_FOV_DEG = 55.0"` appears in the sweep source.

So (A) cannot move without either moving (B) or reworking the pin. **Both readings are
defensible and they produce materially different work**, which is why this was put back
rather than guessed.

### The point that survives either choice

**Setting the cone to 52.640 would not fix the cone/frustum mismatch.** The cone is circular
and the sensor is 16:9; the ~25% shortfall is almost entirely vertical and is a **shape**
disagreement, not an angle one. Matching the cone's angle to the horizontal half-field
narrows it slightly and leaves the vertical gap. That is precisely why the 55 deg cone was
kept as the pre-registered gate in the first place.

---

## 5. Why this stayed open for six weeks — the process finding

**The resolving document is in a third repository.** `/mnt/data/Dual_arm_deployment/` is
neither `isaac_so_arm101` nor `oscbf-piper-fork`, and nothing in the perception line of work
ever grepped it. Every downstream document faithfully propagated the 07-09 defect:

| document | date | what it says |
|---|---|---|
| `CAMERA_STATUS_REVIEW_2026-08-18.md:162-190` | 08-18 | quotes the defect, schedules the measurement |
| `HARDWARE_READINESS_AUDIT_2026-08-18.md:165, :235` | 08-18 | "first hardware-dependent unknown" |
| `p4_validation/T2_fov.txt` | 08-31 | *"AND THE MEASUREMENT ITSELF IS THE OPEN 5.8% fx DEFECT"* |
| `HANDOFF_STEP7/8/9` | 09-01 | all carry it as an open caveat |

None of these was wrong given what it could see. **The failure mode is cross-repo, and it is
worth a standing habit: when a camera, rig or hardware fact looks unresolved, grep
`/mnt/data/Dual_arm_deployment/` as well as the two obvious repos.** The memory entry for
this defect has been corrected from OPEN to RESOLVED and now carries that instruction.

---

## 6. State and next step

* **No source file was edited.** Offline suite: **351 passed**
  (`pytest src/isaac_so_arm101 --ignore=.../live_detect_test.py`; that module is the live ROS
  diagnostic, collected only because of its `_test` suffix, and needs `rclpy` — pre-existing).
* **Nothing committed**, as with Steps 6-9.

**The decision Part 3 is waiting on:** does `52.640` go to the camera sites only — with the
reward cone kept at `55.0` under a name of its own, so the pin becomes intentional — or to
every site including the cone, accepting that `model_399`'s gate is redefined?

**Recommendation: camera sites only, and split the name.** The measurement corrects a
*camera* constant; the cone is a *policy* threshold that was deliberately chosen, is pinned to
a trained checkpoint's headline number, and would not be made correct by this change anyway
(§4). Splitting also removes the accidental coupling that made this a fork at all.

Once chosen, the edit is mechanical and lands together with the two already-approved changes —
**224x126** (`HANDOFF_STEP8` §3.1) and **`core_percentile`** (`HANDOFF_STEP9` §3) — in a
single re-verification pass, followed by the P3 smoke + Isaac replication re-run at the
corrected FOV.
