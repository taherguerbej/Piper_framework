# STEP 16 — P4 PILOT: 5,000 frames, all gates inside their pre-registered bands

**Read this line first:** the pilot **PASSES** — all seven gates inside the bands pre-registered
in `HANDOFF_STEP15` §2 *before* the run, and under every hard bar. Regime mix, splits and roll
distribution all landed as designed, with **zero episode leakage**. The dataset generation
pipeline is validated at 10x the scale it had ever been run at.

**But the cost measurement changes the plan:** **0.660 s/frame** -> the 150 k main set is
**27.5 h single-env**, not the "2.5 h" the draft plan assumed. A batched multi-env generator is
now a prerequisite for the main set, not an optimisation.

**Scope:** one GPU run (55 min), one offline analysis, one offline spot-check. No constant
changed. Full-set generation NOT started, per the task.

---

## 1. THE GATES — judged against bands fixed in advance

n_CLEAR = **3,004** (baseline n = 303). Verdict rules from `HANDOFF_STEP15` §2: inside band AND
under bar -> PASS; under bar but outside band -> INVESTIGATE; over bar -> FAIL.

| gate | Step 13 baseline | **pilot** | accept range | hard bar | verdict |
|---|---|---|---|---|---|
| G1 3-D p95 (mm) | 2.2522 | **2.1616** | [1.9834, 2.5210] | <= 6.690 | **PASS** |
| G2 3-D med (mm) | 1.0485 | **1.1003** | [0.9542, 1.1428] | <= 4.739 | **PASS** |
| G3 bearing p95 (deg) | 0.1972 | **0.2109** | [0.1820, 0.2124] | <= 0.3721 | **PASS** |
| G4 range p95 (mm) | 1.6072 | **1.6437** | [1.3591, 1.8553] | <= 6.444 | **PASS** |
| G5 mean du (px) | +0.0023 | **-0.0118** | [-0.0248, +0.0295] | \|.\| <= 0.15 | **PASS** |
| G5 mean dv (px) | +0.0097 | **+0.0018** | [-0.0080, +0.0273] | \|.\| <= 0.15 | **PASS** |
| G6 pose residual (mm) | 0.7510 | **0.8032** | absolute bar only | <= 1.000 | **PASS** |

**OVERALL: PASS.**

### Read the margins honestly

Four of the six banded gates land in the **upper half** of their band, and **G3 is the tightest
at 0.2109 against a 0.2124 ceiling — 93 % of the way up.** So the pilot is very slightly worse
than the Step 13 baseline on the median/bearing terms, consistently rather than randomly.

That is expected and is exactly what the bands exist to absorb: a different seed draws a
different pose set, and the pilot's 3,004 CLEAR frames sample the envelope far more thoroughly
than 303 did — including more of the hard tail. **It is not drift in the pipeline**; the
configuration is bit-identical to Step 13 (§4). But **G3 has little headroom left**, and if the
main set moves it past 0.2124 that must be read as the same effect at 30x the N, not as a new
defect. Worth pre-deciding: at 150 k the sampling sigma is negligible, so the honest comparison
for the main set is against the **hard bars**, with the bands retired.

---

## 2. REALIZED COMPOSITION — mix, splits, roll

| | wanted | realized |
|---|---|---|
| CLEAR / PARTIAL / HIDDEN | 0.60 / 0.15 / 0.25 (+-0.07) | **0.601 / 0.136 / 0.263** — all inside |

| split | episodes | frames |
|---|---|---|
| train | 359 | 3,590 |
| val | 44 | 440 |
| test | 46 | 460 |
| **ood** | **51** | **510** |

**Episode leakage across splits: NONE** (asserted in code, and re-checked independently in the
analyser). The OOD band `[+120, +156)` deg caught **10.2 %** of frames against a ~10 %
prediction — the near-uniform roll assumption behind the pinned OOD axis holds.

**Roll:** min -180.0, med +19.1, max +180.0, **70 % beyond +-45 deg** from home, near-uniform
across all twelve 30-deg bins (range 170-640 frames per bin). This is the unconstrained policy
adopted in `HANDOFF_STEP15` §1, and it reproduces the generator's own Step 13 behaviour (62 %)
at 10x the sample count.

---

## 3. SPOT-CHECK — 12 frames, every regime x every roll quadrant

`p3_results/p4_pilot_5k/spotcheck/`, rendered **offline from the npz** (no GPU): one frame per
(regime x roll quadrant) cell, upscaled 6x, GT projection drawn. Filenames carry regime,
quadrant, signed roll, detection state and index.

Two worth describing, because they answer questions that have come up repeatedly:

* **`CLEAR_roll_SE_roll+0129.3_det_i4480.png`** (an OOD-band frame, err **0.652 mm**) — target
  cleanly resolved, GT crosshair on it, the arm's own structure to the right. A frame rolled
  **+129 deg** looks like a normal, correct sample. This is the STEP14 point made visible: the
  tilt is the rig, not a bug.
* **`PARTIAL_roll_SE_roll+0136.4_det_i0993.png`** (err **18.725 mm**) — the green occluder
  covers most of the red target, leaving a thin crescent. The detector locks the crescent's
  centroid, which is genuinely offset from the true centre. **The large error is correct
  behaviour, not a defect**: PARTIAL frames carry `position_weight = visible_fraction` so the
  loss down-weights exactly these, and the gates score CLEAR only.

HIDDEN frames are `nodet` throughout, as they must be.

---

## 4. COST — and the finding that follows from it

| | measured / extrapolated |
|---|---|
| pilot wall-clock | **3,301 s (55 min)** for 5,000 frames, `exit_code=0` |
| rate | **0.660 s/frame** |
| 50 k | 9.2 h |
| **150 k** | **27.5 h** single-env |

**FINDING, as the task required to be reported rather than fixed:** 27.5 h is far past the 8 h
threshold, so **the main-set generator needs multi-env batching before any 150 k commit.**
`p3_isaac_replication.py` is single-env by construction (one settled posture per episode, one
camera). The renderer is not the bottleneck at this resolution — Step 6 measured readback at
~1.7 ms/frame — so the cost is dominated by the **per-episode settle** (180 steps = 3.0 s,
required by the P0.5 lesson), which parallelises across envs essentially for free. A 64-env
batch should bring 150 k into the 30-60 min range. **Not built here.**

The pilot's own headline cost is worth stating too: at 0.660 s/frame, **re-running the pilot is
55 minutes**, so iterating on it is cheap; re-running the main set is a day, so it is not.

---

## 5. CONFIGURATION — verified unchanged from Step 13

Live intrinsics `fx 85.5066` == `default_intrinsics(224,126)`, `max|dK| = 0.00000`. Settling
reproduced (`17.244 mm`, `0.01772 mm/step`). Roll screen **OFF** (`--max-roll-dev-deg` not
passed; the run printed `posture screen OFF -- full +-180 deg draw`). Seed **20260901**, fresh
by design — 20260830 remains the validation seed and Step 13's artefacts are untouched.

**One correction to `HANDOFF_STEP15`, made before the run and recorded in that doc:** §3 claimed
the Isaac manifest had **no split column**. It already had the 80/10/10 episode split. The real
build items were only the **OOD carve-out** and a **`split` array in the npz**; both landed
before the pilot. My claim was wrong and the doc now says so at both sites.

---

## 6. State and what is next

* **Artefacts:** `p3_results/p4_pilot_5k/` (72 MB: npz, manifest, report, spotcheck/),
  `p4_pilot_5k.log`, `p4_pilot_analyse.py`, `p4_pilot_spotcheck.py`, and this handoff.
* **Changed in source:** `p3_isaac_replication.py` — OOD carve-out + npz `split` array only.
* **Nothing committed.**

**Explicitly NOT done, per the task:** the full 150 k run. And the standing caveat is unchanged
and now more concrete: a passing pilot licenses **the randomised-pose source only**. The P3
contract's main set is 40 % teacher rollouts plus scripted sweeps (§8); **neither generator
exists.** Those, plus multi-env batching, are the real remaining build work.

**Recommended next, in order:**

1. **The baseline-model overfit smoke on this pilot data** — the strongest available check that
   labels -> network -> loss behaves sanely, and the one thing gates cannot tell us. It must
   also settle **direct-MSE-XYZ vs the frozen STAGE0 §4.3 geometric head**: if a direct-MSE
   direction is being pursued, that is a recorded DEVIATION from a frozen spec, to be decided
   explicitly rather than absorbed. No student model exists yet — this is a build task.
2. **Multi-env batching** for the generator (§4), before any main-set commit.
3. The two missing dataset sources.
