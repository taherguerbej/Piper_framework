# STEP 15 — the two pre-measurements for the P4 pilot: roll has NO tracking window, and the gate bands are pre-registered

**Read this line first:** the P4 pilot task is now fully pinned. The roll-sampling decision is
**closed by measurement**: conditioning on tracking state does NOT narrow the commanded roll
(in-view 88.7 % beyond +-45 deg, tight-tracking **93.2 %** — *wider* than the 88.3 % aggregate),
so the pilot samples roll **unconstrained**, and the "weighted mix near a narrow operational
window" idea is dead — the window does not exist. Gate tolerance bands for judging the pilot
against Step 13 are pre-registered below from an episode-level bootstrap.

**Also corrected here:** a drafted pilot plan (external to this session's record) cited a
"measured ~11 deg operational window from Step 12". **No such measurement exists.** Step 12
measured 88.3 % of samples beyond +-45 deg. Its cost model ("2.5 h full set") is also ~10x off
the measured rate. Both are fixed in the task text in §4.

---

## 1. ROLL, CONDITIONED ON TRACKING STATE — the measurement that closes the decision

Method: `eval_v5s.py` re-run with the per-sample pairing kept — `roll_deg`, `in_view` and
`theta` are computed side by side in the rollout loop, (T, N) aligned; Step 12 had summarised
roll alone. Same checkpoint (`model_399`), same seed 12345, 512 envs x 1050 steps. The gate
re-verified in passing: **ratio 1.0379, PASS**, identical again.
Results: `p05_results/v5s_roll_conditioned/v5s_gate.json`.

| slice (MOVING) | share | roll p05 / med / p95 | dev-from-home med | beyond +-45 deg |
|---|---|---|---|---|
| aggregate (Step 12) | 100 % | — | 92.3 deg | 88.3 % |
| **in-view** | 80.8 % | -92.2 / +52.3 / +136.7 | 86.8 deg | **88.7 %** |
| out-of-view | 19.2 % | -157.9 / -81.2 / +125.9 | 129.0 deg | 86.6 % |
| **tracking tight (theta < 15 deg)** | 37.5 % | -81.2 / **+94.4** / +135.9 | 84.8 deg | **93.2 %** |

STATIC condition agrees (85.4 / 88.2 / 90.5 % respectively).

**Reading:** there is no posture the policy "settles into" while tracking — if anything it
prefers a MORE rolled posture when locked on (median +94 deg). This is the direct consequence
of roll being a null direction in the reward (`HANDOFF_STEP14` §2). Every earlier hypothesis of
a narrow operational band is now falsified at n = 184,341 tracking-tight samples.

**Decision this fixes:** pilot (and main-set) roll sampling = **UNCONSTRAINED**, matching
deployment. The only path to a narrow-roll dataset remains retraining `v5-S` with a levelling
term (Step 14 option 3) — a separate, uncosted decision that would redefine `model_399`'s gate.

---

## 2. PRE-REGISTERED TOLERANCE BANDS — how the pilot passes or fails against Step 13

Derivation: **episode-level (cluster) bootstrap** of Step 13's per-frame CLEAR errors
(n = 303 frames in 50 episodes — frames cluster within a settled posture, so frame-level
bootstrap would understate sigma), B = 4000, seed 20260901. The pilot's own sampling sigma at
~500 episodes is ~0.32x the baseline's, so:

    band = 2 * sqrt(sigma_b^2 + (0.32 sigma_b)^2) = 2.10 * sigma_b

| gate | Step 13 baseline | sigma_b | **accept range** | hard bar |
|---|---|---|---|---|
| G1 3-D p95 (mm) | 2.2522 | 0.1280 | **[1.9834, 2.5210]** | <= 6.690 |
| G2 3-D med (mm) | 1.0485 | 0.0449 | **[0.9542, 1.1428]** | <= 4.739 |
| G3 bearing p95 (deg) | 0.1972 | 0.0073 | **[0.1820, 0.2124]** | <= 0.3721 |
| G4 range p95 (mm) | 1.6072 | 0.1181 | **[1.3591, 1.8553]** | <= 6.444 |
| G5 mean du (px, SIGNED) | +0.0023 | 0.0129 | **[-0.0248, +0.0295]** | \|.\| <= 0.15 |
| G5 mean dv (px, SIGNED) | +0.0097 | 0.0084 | **[-0.0080, +0.0273]** | \|.\| <= 0.15 |
| G6 pose residual (mm) | 0.7510 | — | absolute bar only | <= 1.000 |

**Verdict rules, fixed in advance:** inside band AND under bar -> PASS. Under bar but outside
band -> INVESTIGATE as a defect; do not accept as a new baseline. Over any hard bar -> FAIL.
G6 is a harness bound, not a sampling statistic — no band. Gates are computed on the pilot's
whole CLEAR population (~3,000 frames — 10x the baseline's n, so the baseline's sigma binds).

A note against misuse: these bands assume the pilot is drawn from the SAME design (envelope
postures, 60/15/25 mix, unconstrained roll, fresh seed). They are not valid for a run that
changes any of those.

---

## 3. THE OOD AXIS, PINNED

The replication path settles **one posture per episode** (10 frames each), so horizon roll is
constant within an episode. That gives a clean, already-implementable viewpoint holdout:

> **OOD = every episode whose settled `horizon_roll_deg` falls in [+120, +156) deg.**

~10 % of the circle under near-uniform roll -> ~50 episodes / ~500 frames at pilot scale, read
straight off the existing manifest column. Remaining episodes split **80/10/10 by episode**
(train/val/test). This is exactly the axis STAGE0 §4.6's ">2x OOD error = memorised viewpoints"
trigger wants, and with unconstrained roll adopted it no longer interacts with the sampling
decision. CORRECTION (same day): the Isaac path's manifest ALREADY carries an 80/10/10 episode split
column — the §4 draft's claim that it was missing was wrong. The real build items were only
the OOD carve-out and a `split` array in the npz; both landed before the pilot ran.

---

## 4. THE PILOT TASK TEXT — final, nothing left to discover

```
Task: P4 pilot dataset — 5,000 frames at the final configuration. A PILOT, not the
main set: it validates the randomised-pose SOURCE and the generation pipeline at scale.

Locked configuration (every item below is a DECISION with a citation, not a default):
- camera: HALF_FOV_DEG 52.640, 224x126, core_percentile          (HANDOFF_STEP11)
- target: the 5 cm sim sphere (TARGET_MARKER_RADIUS); the O3 physical-target
  decision is OPEN and irrelevant to sim generation
- housing: hidden                                                 (P3.5)
- visibility mix: 60/15/25 CLEAR/PARTIAL/HIDDEN                   (validated twice)
- roll: UNCONSTRAINED. Measured: v5-S commands 88.3% of samples beyond +-45deg of
  home and conditioning on tracking does NOT narrow it (in-view 88.7%, theta<15deg
  93.2% — STEP15 §1). --max-roll-dev-deg must NOT be passed.
- postures: envelope-wide sampling, same as Step 11/13 — a decision, not a default
- seed: 20260901 (FRESH — the validated 20260830 stays the validation seed),
  500 episodes x 10 frames
- splits: OOD = episodes with settled horizon_roll_deg in [+120,+156) deg; the rest
  80/10/10 by episode. (CORRECTED: the manifest already had the 80/10/10 column;
  only the OOD carve-out and the npz `split` array needed wiring.) No episode
  spans two splits -- asserted in code.

1. Generate 5,000 frames via scripts/vision/p3_isaac_replication.py (the real-renderer
   path), --housing hidden, --frames 5000, --seed 20260901. Wrap in a timeout; chain on
   report.json appearing, not process exit.
2. Score the 8 gates on the pilot's CLEAR population and judge them against the
   PRE-REGISTERED bands in STEP15 §2 — inside band + under bar = PASS; under bar but
   outside band = defect to investigate, NOT a new baseline; over bar = FAIL.
3. Report realized split sizes, realized regime mix, and the realized roll histogram
   (expect near-uniform; ~10% of episodes landing in the OOD band).
4. Report wall-clock and extrapolate: expectation ~0.55 s/frame => pilot ~50 min,
   150k ~22 h single-env. If the extrapolation confirms >8 h for the full set, the
   main-set generator needs multi-env batching — report that as a finding, do not
   build it here.
5. Spot-check: overlays for ~4 frames per regime AND per roll quadrant, so the tilted
   frames are seen as normal rather than rediscovered as a bug (STEP14).

NOT in scope, explicitly:
- the full 150k run (and note: a passing pilot licenses ONLY the randomised-pose
  source — the contract's teacher-rollout and scripted-sweep sources have NO
  generators yet and must be built before any 150k commit)
- the baseline-model overfit smoke: that is the NEXT task, on this data, and it must
  also settle direct-MSE-XYZ vs the frozen STAGE0 §4.3 geometric head — if a
  direct-MSE direction exists, it is a recorded DEVIATION from the frozen spec, not
  a silent reinterpretation.

HAND BACK: gate table vs bands, split sizes, roll histogram, timing extrapolation,
spot-check paths. Then STOP.
```

---

## 5. Provenance and one process note

* New artefacts: `p05_results/v5s_roll_conditioned/` (JSON + log), the conditioned-roll
  extension to `eval_v5s.py` (uncommitted, like the Step 12 diagnostic it builds on).
* The bands script is inline in this doc's §2 derivation (episode bootstrap, B=4000,
  seed 20260901); re-runnable from `p3_results/isaac_housing_hidden_step13/manifest.csv`.
* Process note, honestly: the measurement run was accidentally launched twice; the duplicate
  was killed after ~1 min and the first run's JSON was already complete and is what §1 quotes.
  The duplicate clobbered the first run's console log (same path) — harmless here because
  everything printed is also in the JSON, but it is the second time an output path collision
  has cost a log this week: **give every launch its own log path, always.**
