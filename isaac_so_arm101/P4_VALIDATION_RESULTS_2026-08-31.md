# P4-prep validation — five empirical results

Answers `CC_PROMPT_p4_validation_2026-08-31.md`, which asked for every §7/§8 claim in
`HANDOFF_P4_prep_and_target_sizing_2026-08-31.md` to be **tested, not re-argued**.

**Nothing was changed.** `dual_piper_vision_env_cfg.py` is still 98×70, `git status` clean
for it; no FOV constant, estimator default, `v5-R`, `v5-S` or checkpoint touched; no training,
no main dataset. Every "after" measurement was taken against a hard-linked repo copy with only
that one file un-linked and edited.

Working artefacts, logs and per-test outcome lists: **`p4_validation/`** (with `PROGRESS.md`).

| test | verdict | §7 consequence |
|---|---|---|
| **0** throughput | measured: **0.027 h / 100k frames** (render), main set ≈ **2.5 h** end-to-end | regeneration is CHEAP → most decisions are reversible |
| **1** resolution 98×70→154×112 | **PASS** on all three gates | **proceed as written**, and it is more urgent than §3 said |
| **2** the FOV question | provenance **solved**; the handoff's gap number needs a **correction** | **needs a correction**, and the P4/P6 answer is not symmetric with T1 |
| **3** label/baseline decoupling | **TRUE**, two independent proofs | **proceed** — `core_percentile` is genuinely deferrable to O6 |
| **4** target size | **DIVERGES** from §4.1 | **needs a correction** — the equivalence is false |

---

## TEST 0 — what regeneration actually costs

`p05_throughput.py` had in fact been run (a `p05_throughput.csv` exists, written 15:10 today);
the prompt's premise that it never had is out of date. Both rows, at 154×112, antialiasing Off,
60 timed iterations:

| num_envs | render ms (med) | img/s render | img/s loop | kframes/h | **h / 100k** | GB / 100k |
|---|---|---|---|---|---|---|
| **16** (what `DualPiperVisionEnvCfg` uses) | 6.084 | 2629.8 | 1036.1 | 3730.1 | **0.0268** | 8.03 |
| 1 | 8.340 | 119.9 | 34.9 | 125.7 | 0.7953 | 8.03 |

A repeat 16-env run gave 0.0283 h/100k — a ~5 % spread. The docstring's warning is confirmed
empirically: **per-frame cost at `num_envs=1` is 29.7× the 16-env cost**, so single-env numbers
must not be extrapolated.

**The price tag.** The contract's main set is 150 000 frames (`P3_DATASET_CONTRACT` §13).
At 0.0268 h/100k that is **0.040 h ≈ 2.4 minutes of render + physics**.

**That figure is a floor and should not be quoted alone.** It measures RTX render + annotator
readback + the physics step. It excludes label composition, the ~12–14.5 GB of disk writes, and
— the term that actually dominates — **per-placement settling**. The repo's own settle trap
(`isaaclab-state-readback-traps`, re-confirmed by P3.5) requires ≥5τ ≈ 3 s before any static
measurement. At ~3 000 episodes that is ~2.5 h of settling alone.

> **Regenerating the main set costs on the order of 2.5 wall-clock hours, dominated by
> settling, not rendering.** It is a coffee break, not a budget item.

This is the number the other four tests get weighed against, and it is decisive: **"generate now,
extend later" is safe on cost grounds almost regardless of TESTs 1–4.** It also means the
`radius_m`-in-the-schema argument in §7.1 is no longer load-bearing — it was justified by making
a later extension a data change rather than a contract change, but at 2.5 h a *full regeneration*
is affordable anyway. Add `radius_m` because it is nearly free and obviously right, not because
the alternative is expensive.

---

## TEST 1 — the resolution fix: **PASS**, all three gates

### The A/A baseline, then the diff (steps 1–3)

Pre-existing failure, recorded so it is not misread as damage: **`perception/live_detect_test.py`
fails at collection with `ModuleNotFoundError: rclpy`** (ROS is not in the venv) in *both* trees.
It is excluded by `--ignore`; it is unrelated to resolution.

With that one exclusion, across `perception`, `contract`, `bridge`, `teacher_compat`,
`rsl_rl_patches`:

| | outcomes | result |
|---|---|---|
| BEFORE (98×70) | 319 | **319 PASSED** |
| AFTER (154×112) | 319 | **319 PASSED** |
| per-test outcome `diff` | — | **empty** |

Lists are kept at `p4_validation/T1_suite_{BEFORE,AFTER}.txt` — test IDs with outcomes, not just
a total, so the diff is over identities.

> **Method note, because it cost a wrong intermediate reading.** A `src`-only copy is not a valid
> harness. `test_labels.py:30-34` resolves `_REPO = parents[3]` and reads
> `scripts/analysis/p05_resolution_sweep.py`; against a src-only tree two tests fail with
> `FileNotFoundError`. `test_noise_check.py:108` additionally self-skips on missing
> `logs/rsl_rl/<run>`. My first two readings (2 failed, then 8 skipped) were artefacts of an
> incomplete copy. The correct harness is a repo-root hard-link copy including `logs/`.

### The decisive structural check (step 4)

Adapting `v5r_a05_config_diff.py` into a canonical dump (so the two trees can be walked by two
processes with different `sys.path`), fully instantiated config trees:

| cfg | leaves | differing paths |
|---|---|---|
| **`DualPiperV5SEnvCfg`** | 764 | **0 — EMPTY** |
| **`DualPiperV5REnvCfg`** | 852 | **0 — EMPTY** |
| `DualPiperVisionEnvCfg` (positive control) | 922 | **exactly 2**: `scene.wrist_cam.width` 98→154, `scene.wrist_cam.height` 70→112 |

This is conclusive where the suite is only suggestive: **the instantiated training input for
`v5-R` and `v5-S` is bit-identical**, so `model_399` and its determinism cannot be affected. The
vision cfg's two differing paths are exactly the intended change and nothing else — the positive
control proves the instrument would have seen collateral damage had there been any. No training
was re-run, as required.

### The two named files (step 5)

`test_p05_resolution_geometry.py` + `test_labels.py`: **56 passed before, 56 passed after.**

### The live render (step 6)

Rendering through `DualPiperVisionEnvCfg().scene.wrist_cam` — the object the trainer actually
spawns, not a camera rebuilt from `labels`' own constants:

| tree | K_live | max&#124;ΔK&#124; vs `labels.default_intrinsics()` |
|---|---|---|
| **AFTER 154×112** | fx=fy 53.9160, cx 77, cy 56 | **8.51e-07** |
| BEFORE 98×70 (control) | fx=fy 34.3102, cx 49, cy 35 | **28.00000** |

`focal_length` = 7.336424481592235 = `_focal_length_for_half_fov(55.0, aperture)` → **still
solved, not hand-set**. K stable across all 5 frames.

On the 8.51e-07: that is **0.223 of one float32 ULP** (ULP at 53.916 = 3.81e-06); casting both
matrices to float32 gives exact equality. It prints as `0.00000` under
`p3_isaac_replication.py:484`'s own `{:.5f}`, and clears that file's `dK > 0.05 → ABORT` gate by
58 784×. It is the float32 GPU readback of a float64 analytic value, **not** a resolution
mismatch. (The ad-hoc script's own `VERDICT` line reads FAIL only because it tests `dK == 0.0`
exactly — a stricter condition than the repo's contract, and unreachable through a float32 buffer.)

**The control is the finding worth carrying forward:** at today's 98×70 the live camera disagrees
with the labeller by **28.0**, i.e. **560× over `p3_isaac_replication`'s own abort threshold**.
The §3 split is not cosmetic — as the tree stands, the training env would *abort* the contract
test the P3.5 replication passes.

**Verdict: §7.2 should proceed as written.** The blast radius is exactly as claimed, and the
change is more urgent than §3 presented it.

---

## TEST 2 — the FOV question

### 2.1 Provenance — the most valuable part, and it dissolves O4

Both in-repo numbers trace to **one** measurement: the ZED wrapper's published `camera_info`,
`fx = fy = 183.23`, `cx = 240.9`, `cy = 139.4` at 480×270 (`CLAUDE_CODE_TERMINAL_2026-07-09.md`).

| construction | value | in-repo constant |
|---|---|---|
| `atan(cy/fy)` — axis to the **bottom** edge | **37.264°** | **37.3** (`dual_piper_v5s_obs.py:94`) |
| `atan((H−cy)/fy)` — axis to the **top** edge | 35.480° | — |
| `atan((H/2)/fy)` — **half the total** vertical FOV | **36.382°** | **36.4** (`STRATEGY_V2 §P0.6`) |
| `atan(cx/fx)` | 52.743° | 52.7 (`:93`) |
| `atan((W/2)/fx)` | 52.640° | 52.6 (`STRATEGY_V2`) |

> **Neither constant drifted. They are the same K under two different conventions.** `cy = 139.4`
> sits +4.4 px below the image centre, so the real vertical field is **asymmetric — 37.26° down,
> 35.48° up**. 37.3 is the larger asymmetric half (principal-point convention); 36.4 is half the
> total (image-centre convention). Both are exactly right about different quantities.

**Which should be authoritative: 36.4°.** `labels.vertical_half_fov_deg` is
`atan((0.5·height)/K[1,1])` — the image-centre convention, and the sim's `cx,cy` *are* exact
centres. Comparing like with like:

* **vertical gap = 46.09 − 36.38 = +9.68°**, not the handoff's +8.79° (which compared the
  sim's centred half against the real camera's *asymmetric* half).
* horizontal gap = 55.00 − 52.64 = **+2.36°**.

If the open 5.8 % `fx` defect resolves toward the physics-implied 193.8, the real vertical half
becomes 34.86° and the gap widens to **+11.23°** — so the 5.8 % defect and the FOV gap are the
same measurement and should be settled together, not separately.

### 2.2 What the O4 ambiguity costs: essentially nothing

`ZED_HALF_FOV_V_DEG` has exactly one consumer — the `in_rect` indicator at
`dual_piper_v5s_obs.py:210-211`, which the module's own docstring designates
"for logging beside the circular cone — never for reward and never for the gate". Monte-Carlo
over 400 k directions uniform in the 55° cone:

| `ZED_HALF_FOV_V_DEG` | in-rectangle fraction |
|---|---|
| 37.3 | 74.89 % |
| 36.4 | 73.28 % |
| 35.72 (physics-implied fx) | 72.02 % |

**Cost of leaving O4 unreconciled: a 1.6 pp shift in one logged number.** It is a documentation
defect, not a numerical one. Fix it by writing down which convention is meant — reconciling to
36.4 for consistency with the labeller — and it is closed.

### 2.3 The 9.68° gap, framed correctly, in mm

Ground-truth error *inside* the dataset is zero by construction (`make_label` projects through
the sim's own K). The error is a **deployment** error: a real image resized to 154×112 and read
by a network whose pixel→ray map is `K_sim`. At Z = 0.5 m, against a measured 2.04 mm floor:

| offset from principal point | **stretch** resize (16:9→11:8) vertical err | **aspect-preserving** (crop then scale) |
|---|---|---|
| 5 px | 13.5 mm | 3.8 mm |
| 10 px | 27.0 mm | 7.7 mm |
| 20 px | 53.9 mm | 15.4 mm |
| 30 px | 80.9 mm | 23.0 mm |
| 45 px | 121.3 mm | 34.6 mm |

**This surfaced a lever the handoff does not mention at all.** The naive resize 480×270 → 154×112
breaks aspect (16:9 → 11:8), giving an `fy` ratio of **1.410** and 13.5–121.3 mm of vertical
error — **6× to 60× the entire error budget**. Cropping to 11:8 first and scaling uniformly drops
the same column to 3.8–34.6 mm. **The resize convention is worth more than the FOV constant is,
it is free, and it is not currently written down anywhere.**

### 2.4 P4 or P6? — and the asymmetry with TEST 1

**P4, on the ground that it lands before generation** — but it is *not* the cheap, contained
change TEST 1 turned out to be, and the plan should not assume it is:

* `HALF_FOV_DEG = 55.0` is **duplicated at three sites** — `labels.py:74`,
  `dual_piper_v5s_obs.py:71`, `p05_resolution_sweep.py:210` — tied together by
  `test_labels.py::test_half_fov_agrees_with_the_policy_and_the_sweep`, and pinned by
  `contract/tests/test_stage0_contract.py`.
* `labels.HALF_FOV_DEG` drives `default_intrinsics()`, hence **every label**.
* `v5s_obs.HALF_FOV_DEG` defines the **pre-registered 55° headline gate** and `in_view_frac` —
  the very metric `model_399` was accepted on (static in-view 0.7786, gate 1.0379).

So where the resolution change provably cannot touch `v5-R`/`v5-S` (config diff empty), **an FOV
change redefines the v5-S acceptance metric.** The trained weights are unaffected, but the number
the standard was adopted against would no longer mean the same thing. That is a re-pre-registration
question, and it is the reason this is a decision rather than an edit.

**Recommendation: do TEST 1's resolution fix now; do not bundle the FOV change with it.** Decide
the resize convention (2.3) first — it is free and buys more — then treat the FOV re-render as its
own scoped change with the v5-S gate implication stated up front.

---

## TEST 3 — the decoupling claim (Q3) is **TRUE**

### Step 1 — the existing artefacts already answer it

Both P3.5 reports carry all four reductions computed against **one** label set in a single pass:

| | frames | seed | `round_trip_clear` | `regime_counts` | n per method |
|---|---|---|---|---|---|
| `isaac_housing_hidden` | 500 | 20260830 | one block, n=301 | one census | 301 / 301 / 301 / 301 |
| `isaac_housing_visible` | 500 | 20260830 | one block, n=86 | one census | 86 / 86 / 86 / 86 |

`round_trip_clear` and `regime_counts` are **single, label-side blocks — not per-method** — and
all four methods report an identical n. That *is* the demonstration: one label set, four
reductions, one run. **Step 3 (rendering new frames) is therefore unnecessary and was not run.**

### Step 2 — AST proof, not grep

Two independent scans agree (grep is unusable here: `labels.py`'s own docstring names
`depth_reduce` in the sentence explaining why the label does *not* come from depth — exactly how
the P0.6 tripwire misfired):

* **Transitive import closure of `labels.py` = `{geometry, labels}`.** `depth_reduce` and
  `baseline_estimate` are absent — `labels` cannot reach the reduction path even at *import* time.
* **Reachable call graph from `make_label`** = 8 functions across 2 modules
  (`labels.{make_label, point_cam_from_world, classify_regime, in_frustum, position_weight}`,
  `geometry.{project, transform_point, invert_transform}`). Reachable forbidden modules:
  **NONE**.
* **Reverse control** (the check that proves the scan can find a real edge):
  `baseline_estimate` → `depth_reduce` is **True**, and `baseline_estimate` → `labels` is **False**.
* Name scan of all six label-composition functions with docstrings stripped: no depth/reduction
  names.

> **Switching `core_median` → `core_percentile` cannot invalidate a stored label.** No coupling
> exists. §7.7 is right and the choice is genuinely deferrable to O6 — which TEST 0 reinforces:
> even if it were wrong, regeneration is 2.5 h.

---

## TEST 4 — target size: reality **DIVERGES** from §4.1

Design as the prompt required: **paired** (both sizes rendered at the *same* placement), two
sphere prims spawned with one parked (radius is baked at spawn — P3.5 deviation #2), `n_core`
logged per frame, distances 0.30 m and 0.50 m, seed 20260831 shared across both resolution runs.
30 placements per distance; 240 detected frames total.

**The assumption §4.1 rests on holds, so a divergence is attributable.** `n_core` = **3.0 px in
all eight cells**, at the 1.0 px core-radius floor in ~100 % of frames. ρ really is identical
across sizes, as predicted. The test is falsifiable and it fired.

### 4c — measured beside the prediction, at Z = 0.50 m, 154×112

| diameter | n_mask pred → **meas** | bearing pred → **meas** | range pred → **meas** | total pred → **meas** |
|---|---|---|---|---|
| **5 cm** | 24 → **25.5** | 1.89 → **1.21 mm** | 0.64 → **1.42 mm** | 2.00 → **2.04 mm** |
| **3 cm** | 12 → **9.0** | 2.68 → **1.55 mm** | 1.10 → **1.31 mm** | 2.89 → **2.38 mm** |

Footprints are predicted well. The *total* for 5 cm is predicted almost exactly (2.00 vs 2.04 mm)
— but that agreement is a coincidence of two offsetting term errors: bearing is over-predicted
(1.89 vs 1.21) and range under-predicted (0.64 vs 1.42).

### 4a — the paired contrast, which is the real test

Medians of differences (not differences of medians), with bootstrap 95 % CI and an exact sign test:

| Z | metric | 5 cm | 3 cm | paired Δ | 95 % CI | sign p |
|---|---|---|---|---|---|---|
| **0.50 m** | bearing | 1.21 | 1.55 | **+0.41** | [+0.02, +0.66] | **0.043** |
| | range | 1.42 | 1.31 | +0.02 | [−0.55, +0.21] | 0.585 |
| | **total** | 2.04 | 2.38 | **+0.05** | [−0.39, +0.56] | **0.855** |
| **0.30 m** | total | 1.29 | 0.99 | +0.00 | [−0.24, +0.14] | 0.855 |

* §4.1 predicts total 2.00 → 2.89 mm, a **+0.89 mm (+45 %)** degradation. Measured paired
  difference: **+0.05 mm, CI spanning zero, p = 0.86.** **Not detected.**
* The **bearing** term degrades as predicted and significantly (+0.41 mm, p = 0.043) — but by
  ~⅓ of the predicted amount.
* The **range** term does **not** degrade (+0.02 mm, p = 0.585). **§4.1's flagged
  "counterintuitive" inverted-range result — the one claim the handoff most wanted checked — is
  NOT confirmed by the renderer**, even though its stated precondition (ρ identical) does hold.

### 4b — the load-bearing equivalence claim is **FALSE**

3 cm @ 154×112 vs 5 cm @ 92×67. Footprints match by construction ((R/Z)·f_px = 0.8087/Z vs
0.8052/Z) **and in the render** — so the premise is satisfied and the comparison is fair:

| Z | n_mask (A vs B) | total A | total B | paired Δ | 95 % CI | sign p |
|---|---|---|---|---|---|---|
| 0.50 m | 9.0 vs 8.5 | 2.38 | 3.63 | **+1.63 mm** | [+0.70, +1.87] | **0.0003** |
| 0.30 m | 24.5 vs 24.5 | 0.99 | 2.21 | **+1.07 mm** | [+0.74, +1.27] | **0.0014** |

> The equivalence predicts **no difference**. Measured: the low-resolution arm is worse by
> **1.6 mm at 0.5 m and 1.1 mm at 0.3 m — comparable to the entire 2.0 mm error floor** — at
> matched footprint, on identical placements, p ≤ 0.0014. **Sphere size and resolution are not
> the same knob.**

### Why — the mechanism

Expressing the same centroid error in **pixels** rather than mm separates the two:

| | across the 8 cells |
|---|---|
| n_mask | 3 → 68 (**41×** span) |
| centroid error **in pixels** | 0.109 → 0.174 px (**1.60×**) |
| the same frames **in mm** | 0.66 → 3.05 mm (**4.62×**) |

ρ(n_mask, bearing_px) = **−0.129, p = 0.045**. Stated fairly: **§4.1's footprint term is real and
in the predicted direction, but it is an order of magnitude too small to carry the prediction.** A
41× change in footprint moves the pixel-domain error 1.6×. Almost all of the 4.6× spread in mm is
the `Z / f_px` conversion — and **size moves footprint only, while resolution moves footprint *and*
`f_px`.** That missing factor is precisely what the equivalence assumes away.

So the split that matters for the plan:

* §4.1 is **right** that footprint matters and that smaller is somewhat worse.
* §4.1 is **wrong** in the specific claim §7 leans on — the size↔resolution equivalence — because
  it requires `f_px` to be absent, and it is not.

### What this changes

1. **Shrinking the target is cheaper than feared.** 3 cm costs ~0.4 mm of bearing and nothing
   measurable in total at 0.5 m — not the +0.89 mm §4.1 projected. The case against a size family
   is weaker than the handoff's numbers implied, though §2's "either commit to (c) or stay clean
   on (a)" argument is untouched by this and remains the stronger reason.
2. **Dropping resolution is more expensive than feared**, which independently reinforces TEST 1.
   The measured 5 cm total at 0.5 m is 2.04 mm at 154×112 and **3.63 mm at 92×67**.
3. **The §4.1 table should not be used to size an error budget.** Its 5 cm total is right only by
   cancellation, and its range column does not survive contact with the renderer. Re-derive the
   floor model with `f_px` carried explicitly, or quote measurements.

---

## Recommendations against §7

| § | item | verdict |
|---|---|---|
| 7.1 | `radius_m` into the schema now | **proceed** — but the justification is wrong. TEST 0 shows regeneration is ~2.5 h, so "extension is a data change" is not load-bearing. Add it because it is nearly free. |
| 7.2 | resolution 98×70 → 154×112 | **proceed as written.** Fully validated; and the 98×70 live camera is 560× over `p3_isaac_replication`'s abort threshold, so this is a live defect, not a tidy-up. |
| 7.3 | main set at 5 cm only | **proceed** — strengthened, though not for §4.1's reason. Size matters *less* than claimed; resolution matters *more*. |
| 7.4 | held-out 3/4/6 cm eval set | **proceed** — and TEST 0 makes it near-free. TEST 4 raises its value: the size penalty is now an open measured question, not a settled analytic one. |
| 7.5 | radius head / sphere fit at O6 | **unaffected** by these tests; defer as written. |
| 7.6 | housing decision + URDF filing | **unaffected**; proceed. |
| 7.7 | `core_percentile` decided but off the critical path | **proceed** — TEST 3 proves the decoupling outright. |
| §6 | the FOV gap | **needs a correction**: +9.68°, not +8.79°. O4 is a convention clash, not drift, and costs 1.6 pp of one logged metric. **The unlisted resize convention is the bigger lever** (13.5–121.3 mm vs 3.8–34.6 mm). Do not bundle with 7.2 — it redefines the v5-S gate. |

### Answers to §8

1. **5 cm-only right?** Yes, and TEST 0 removes the risk: regeneration is ~2.5 h, so this is
   reversible. The unpriced-throughput gap does **not** change the answer — it makes it safer.
2. **Is "size variation is a down payment on (c)" sound?** Not tested here (it is an argument, not
   a claim about the renderer). TEST 4 does weaken its *quantitative* support: the cost of small
   targets was overstated. The qualitative argument stands on its own.
3. **Does `core_percentile` gate generation?** **No** — TEST 3, two independent proofs.
4. **FOV gap: P4 or P6?** **P4**, but as its own scoped change, not folded into 7.2 — see 2.4.
5. **Measure throughput first?** It is measured. **~0.027 h/100k render, ~2.5 h end-to-end**, and
   it makes several §7 decisions reversible.
6. **Is anything in §4–§5 wrong?** **Yes — §4.1.** The equivalence is false (p ≤ 0.0014), the
   inverted-range result is not reproduced, and the size penalty is roughly a third of predicted.
   §4.2's `radius_m`/known-radius reasoning and §5 were not tested and are untouched by this.

**Not acted on, as instructed.**
