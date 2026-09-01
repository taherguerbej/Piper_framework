# STEP 12 — six sessions committed, the roll question answered, and the v5-S gate re-checked

**Read these three lines first:**

1. **Steps 6-11 are committed** — `113277443`, 317 files, +211,978 / -102. Six sessions of
   untracked work now has a safety net.
2. **The roll question from `HANDOFF_STEP9` §4 is ANSWERED, and it goes the OPPOSITE way to
   what was feared.** `model_399` commands a roll distribution **wider** than the P3 generator
   samples (88.3% of samples beyond +-45 deg from home, against the generator's 62%). The
   unconstrained draw is correct; **`--max-roll-dev-deg` should stay OFF**.
3. **The v5-S gate reproduces its baseline EXACTLY** under the final triple:
   `0.8081 / 0.7786 = 1.0379`, to four decimal places, paired-anchor gap `0.000e+00`. Outcome
   1 of the three pre-registered: **passes similarly -> proceed.**

**Scope:** one commit, one GPU run (the gate, carrying the roll diagnostic). No P4 dataset
generated. No constant changed.

---

## 1. THE COMMIT

`113277443` on `version-deployment-package`. Working tree clean afterwards.

Covers the whole Step 11 §6 "Changed" list, the P3 scripts untracked since Step 6, every
Step 6-11 handoff, the P1-P4 specs and contracts, `p4_validation/`, `scripts/vision/`,
`src/isaac_so_arm101/{bridge,contract,rsl_rl_patches}/`, `tools/`, and the oscbf-fork changes.

### Three deliberate exclusions

| excluded | why |
|---|---|
| `logs/` (**1.2 GB**) | already gitignored |
| `tmp/`, `AIOS/` | not this work; **`AIOS` is its own git repo** and must not be swallowed |
| `*.npz` (~40 MB) | the P3 image/depth payloads — **regenerable in ~5 min** from the committed scripts and seed |

A new `.gitignore` rule carries that reasoning inline, and states the boundary precisely:
each run's `report.json`, `manifest.csv`, `overlays/` and `run.log` **are** tracked, because
those are the evidence the handoffs cite; only the pixel payload is dropped.

**`p05_results/prereg_predicted_floor.csv` is explicitly NOT ignored** — the frozen
pre-registration that `test_p05_resolution_geometry.py` reads. Without it that test silently
*skips* rather than fails, which is the worst of both worlds. It was already tracked and
unmodified, which is why it does not appear in the commit.

---

## 2. THE ROLL DISTRIBUTION `v5-S` ACTUALLY COMMANDS

### How it was measured

A **read-only** diagnostic added inside `eval_v5s.py`'s rollout loop: it reads
`_optical_frame_world_pose` and `robot.data.joint_pos`, consumes no RNG and mutates no state,
so the gate is unaffected. Recorded there rather than in a separate rollout **so the answer
comes from exactly the rollout the gate scores**. The roll definition is character-for-character
the one `p3_isaac_replication._horizon_roll_deg` uses -- world-DOWN expressed in the optical
frame, measured from image-down (+Y) toward image-right (+X) -- so the two are directly
comparable rather than merely similar.

### The measurement

`model_399`, 512 envs x 1050 steps, seed 12345, after the 90-step settle. n = 491,520 samples
per condition.

| | MOVING right arm | STATIC right arm |
|---|---|---|
| roll p05 / med / p95 | -124.4 / **-1.3** / +136.5 deg | -128.8 / **+42.0** / +134.6 deg |
| roll min / max | -180.0 / +180.0 deg | -180.0 / +180.0 deg |
| deviation from home (+45.6 deg): med / p95 / max | **92.3** / 162.7 / 180.0 deg | 84.7 / 162.1 / 180.0 deg |
| **beyond +-45 deg from home** | **88.3 %** | 86.0 % |
| beyond +-30 deg | 92.5 % | 90.9 % |
| `left_joint6` min / med / max | -0.850 / +0.068 / +1.588 rad | -0.938 / +0.174 / +1.602 rad |

### The verdict — the generator was right and the screen was wrong

| source | beyond +-45 deg from home |
|---|---|
| P3 generator, unconstrained (the Step 11 final run) | 62 % |
| **`v5-S` `model_399`, actual** | **88.3 %** |
| P3 generator with `--max-roll-dev-deg 30` (Step 9) | **0 %** |

`HANDOFF_STEP9` §4 raised the concern that the generator's near-uniform +-180 deg draw might
be training the perception student off-distribution, because the deployed roll "is emphatically
not uniform over the envelope". **The measurement says the opposite.** The trained searcher's
roll distribution is *wider* than the generator's; the unconstrained draw slightly
UNDER-samples extreme rolls relative to deployment.

**Consequences, stated plainly:**

* **`--max-roll-dev-deg` should stay OFF for dataset generation.** The Step 9 `roll30` run,
  which I produced on request and which looked "correct" because it matched the live view, is
  the off-distribution one -- it contains 0 % of a regime that is 88 % of deployment.
* Its measured side-effect now reads the other way too: constraining roll moved in-frame
  structure 29.1 % -> 43.7 %, and that was moving **away** from the deployment distribution,
  not toward it.
* The flag stays in the source as an opt-in diagnostic. It should not become a default, and
  `p3_results/isaac_housing_hidden_224x126_roll30/` should not be used as a dataset.

### The nuance that matters for how this is described

**`left_joint6` alone spans only -0.85 .. +1.59 rad (-49 .. +91 deg).** The full +-180 deg
apparent roll comes from the **whole arm reorienting**, not from the wrist joint. "Wrist roll"
and "horizon roll" are different quantities here, and only the second one is what the image
sees. Anyone tempted to constrain this by clamping `left_joint6` would be clamping the wrong
thing and would not narrow the image roll much at all.

---

## 3. THE v5-S GATE, RE-CHECKED UNDER THE FINAL TRIPLE

`model_399` unchanged, `scripts/rsl_rl/eval_v5s.py` with defaults unchanged (the command
`HANDOFF_stage3h` records), under 52.640 deg camera FOV / 224x126 / `core_percentile`.

| | recorded baseline (Stage 3h) | **re-check** |
|---|---|---|
| `in_view_frac` MOVING | 0.8081 | **0.8081** |
| `in_view_frac` STATIC | **0.7786** | **0.7786** |
| **ratio** (bar >= 0.95) | **1.0379** | **1.0379 — PASS** |
| paired anchor gap | — | `0.000e+00` rad |

Exact JSON values: `ratio = 1.0379092113688513`, `moving = 0.8080750107765198`,
`static = 0.7785604000091553`.

**Pre-registered outcome 1: passes similarly -> proceed.**

It does not merely pass, it **reproduces the baseline to four decimal places**. That is what
`HANDOFF_STEP11` §2's config-tree diff predicted -- `v5-S`, 679 leaves, ZERO substantive
differences -- and this run converts that from a construction argument into a measurement.

**Why this was never really at risk, stated so the next reader does not over-read it:** the
final triple changes the CAMERA, and `v5-S` does not use the vision env cfg. The one thing
that could have leaked was the `HALF_FOV_DEG` split, and that was designed precisely so the
reward cone stayed at 55.0. The gate is the evidence that the split held end to end.

### Sanity block, for the record

| metric | MOVING | STATIC |
|---|---|---|
| in-image fraction (real ZED rect) | 0.7565 | 0.7025 |
| bearing error mean / p50 / p95 (deg) | 32.19 / 20.28 / 100.07 | 35.01 / 20.94 / 112.81 |
| RMS \|a\| | 0.7193 | 0.7134 |
| mean \|a_j6\| (null DOF) | 0.2137 | 0.2163 |
| min inter-arm distance (m) | 0.0577 | 0.0621 |

---

## 4. Changes to `eval_v5s.py`

Two edits, both confined to the diagnostic:

1. the read-only roll/joint recording and its summary block;
2. `_optical_frame_world_pose` imported directly from `dual_piper_v5s_obs` rather than through
   `mdp` -- it is private, so `from ... import *` does not re-export it. This crashed the first
   attempt; it is the same class of trap as the `import *` visibility issue that hid
   `POINTING_CONE_HALF_FOV_DEG` from the contract scanner in Step 11.

The gate arithmetic is untouched. `HALF_FOV_DEG` in that file is an **alias** to
`POINTING_CONE_HALF_FOV_DEG` (55.0), so `COS_FOV` is unchanged -- which the bit-exact
reproduction of the baseline independently confirms.

---

## 5. State and what is next

* **Committed:** `113277443`. The `eval_v5s.py` roll diagnostic is NOT in it (it was written
  after) -- it is uncommitted in the working tree along with this handoff.
* **Not done, as instructed:** no P4 main dataset generation, regardless of outcome.

**The critical path is now clear of its blockers.** Resolution, FOV and estimator are decided,
applied and re-verified; the gate is intact; the roll question is answered in favour of the
existing default. What remains for the perception student is the thing that has been the real
blocker since Step 8 §6 item 4:

> **there is still no P4 main-set generator.** Everything upstream of it is now settled.

Two smaller items, both non-blocking: `p3_isaac_replication.py`'s **flag-off path** has still
not been re-verified since the roll patches (a 5-minute no-flag run closes it), and **O6** --
real ZED depth noise, the one place `core_percentile` could flip back to `core_median` -- still
needs hardware.
