# STEP 19 — review of the "P4 smoke, part 2" prompt, before launch

**Read this line first:** the prompt is **sound and launchable after four fixes**, none of
which change its intent. It correctly makes the §4.3 depth-route decision as a **recorded
deviation (D1)** rather than a silent swap — the exact thing STEP17/18 reserved for the
operator — and carries every STEP17 lesson (best-in-budget scoring, seed averaging, the
GT-(u,v) control as arbiter, per-launch artefact directories). Nothing was run; this step
is a pre-launch audit of the task text against the record.

---

## 1. VERIFIED CORRECT (checked against sources, not from memory)

| claim in the prompt | check | result |
|---|---|---|
| train = 2,640 position-loss frames: 2,155 CLEAR + 485 PARTIAL | pilot npz `split`×`regime` counts | **exact match** |
| baseline_estimate ~1.10 mm | STEP16 G2 realized = 1.1003 mm | match |
| §4.6 ">2x" trigger | STAGE0 metric 9, OOD ÷ in-dist ≤ 2.0x | match |
| L_heat ~97.5 % of head (b) loss at plateau | STEP17 §3B | verbatim |
| standing rules | STEP17 §6 + STEP18 §4 | all four present |
| route floor 4.097 vs core_percentile 1.087 mm | STEP17 §2 table | verbatim |

The "REPORT ONLY" softening of §4.6's escalate-to-fallback wording is fine **because it is
stated** — at ~330 CLEAR OOD frames an escalation decision would be premature anyway.

## 2. THE FOUR FIXES (ranked)

1. **Pin Phase B's LR and budget.** "Single fixed budget, one config, no tuning" names
   neither the step count nor the LR — the two knobs most able to tilt the head-to-head.
   STEP17 ran 3e-4 with a head-(b)-only 3e-3 diagnostic retry; if the implementer chooses
   per-head, the comparison is contaminated. Add: *LR 3e-4 both heads (the retry does not
   carry), budget = N steps, recorded in the launch config before the first result.*
2. **"~500 OOD frames" is wrong under the CLEAR-only eval rule.** From the npz: OOD 510
   total but **328 CLEAR**; test 281, val 240 CLEAR. The item-5 ratio is 328-vs-281.
   Say ~330.
3. **The gitignore will re-bite (ninth instance of the STEP18 §4 pattern, pre-announced).**
   `p3_results/p4_smoke*/*.pt` is one level deep; per-launch directories put checkpoints
   at `p4_smoke_p2/<launch_id>/*.pt`, which `*` (no `/` crossing) does NOT match. Extend
   to `p3_results/p4_smoke*/**/*.pt` and `git check-ignore` per expected path both ways.
4. **State what the 950 HIDDEN train frames do.** "2,640 position-loss frames" implicitly
   excludes them — the spec-faithful reading (§4.4 masks L_heat too; L_conf out of scope)
   and the one that keeps both heads' data identical. Feeding HIDDEN negatives to head (b)
   only is a plausible silent "improvement"; one sentence forecloses it.

## 3. TWO SMALLER EDITS

* **"D1a" dangles** — the deviation block defines only D1, then folds judgement call (A)
  "into the same revision as D1a". Label D1a (route) / D1b (actual-scale mapping) at first
  mention, or drop the suffix; the block is echoed verbatim into the next handoff.
* **Seed pairing is cosmetic** — STEP17's 13x spread was at FIXED seed (cuDNN backward
  nondeterminism). Three runs/head is right; "same three seeds" does not make matched
  pairs — add a line that within-seed head differences are not to be read as paired.
  (Do not switch on `torch.use_deterministic_algorithms` to force it: different kernels,
  slower, a new variable.)

## 4. SECOND PASS — the amended prompt (items 2/3/6 rewritten)

All six edits from §2-3 were taken; the three amendments (constant LR + batch + no-aug
pinned; val-selected checkpoints every 250 steps; a pre-registered default-(a) decision
rule) are improvements. What is still loose, ranked:

1. **"margin outside the across-run spread" is undefined at n = 3.** Pin it as
   NON-OVERLAPPING RANGES: overturn iff every head-(b) run's OOD median is below every
   head-(a) run's. Any pooled-SD construction on three points is fiction. And name the
   metric: ABSOLUTE OOD median (CLEAR), not the test-vs-OOD ratio — a head can own the
   better ratio and the worse absolute error.
2. **Median alone can adopt the worse tail.** STEP17 §4: head (a)'s per-frame errors ran
   1.4-4.8 mm against a 0.11 mm median. The 20 mm deployment budget is a tail question.
   Either declare p95 explicitly non-deciding, or add a guard: (b) overturns only if its
   OOD p95 is also not worse. Recommended: the guard.
3. **Close the L_heat door.** Under the rule, a (b) loss attributable to §4.4 term scaling
   still adopts (a). Say a later §4.4 reweight is a NEW pre-registered experiment, not a
   reopening.
4. **Val numbers become selection-biased** (24 candidates/run); test/OOD are the clean
   numbers — label it in the table caption. If a run's selected step is the final eval,
   flag the budget as binding; "no tuning" forbids extending.
5. **Batch = 32** (the STEP17 script's `--batch`; plain Adam, no schedule, no aug — the
   pins match what exists). 6,000 x 32 = 192k samples ~ 73 epochs over 2,640 frames.
   `--steps-b` defaults to 4000 — 6,000 must be passed explicitly; write
   `<launch_id>/config.json` before step 0 since no launch-config file exists yet.
6. **Baseline (iii) per split, same CLEAR frames — the numbers exist.** The script
   hardcodes 1.10/2.16 whole-pilot. `manifest.csv` carries per-frame `err_mm`, row-aligned
   with the npz (verified: max |d point_cam| 1.1e-7). CLEAR med/p95 mm: train 1.103/2.172,
   val 1.108/2.112, test 1.100/2.105, **OOD 1.063/2.152** — OOD/test 0.97, i.e. the
   geometric estimator is viewpoint-blind by construction, the right reference for the
   >2x reading.

## 5. NEXT

Pin 1 (and 2 if taken), fold 3-6 as one-liners, then launch. No artefacts produced this
step; nothing committed.

## 6. THIRD PASS — the resume prompt (D1c, Phase A-redo under ray, Phase B)

D1c is stated correctly (1 mm at 16.0 deg checks out); the one-axis-control rule is the
right generalisation of STEP20 §2's 3x2 table. Launch-ready after two pins:

1. **The line-368 unit test needs a pinned range, a negative control, and a home.** A 1-px
   disk percentile has a sphere-shape floor that grows with range (fx 85.5, r 25 mm, worst
   0.7 px centre offset): 0.34 mm at 0.5 m, 0.77 at 0.75 m, **1.38 mm at 1.0 m**; 6-8 % of
   CLEAR frames per split sit >= 1 m (p95 range ~1.03 m). Gate the bearing sweep at
   Z = 0.5 m, REPORT it at 0.3/0.75/1.0 m. Assert the z-offset variant FAILS above 16 deg
   (teeth; one-axis control). Put the numpy reference in `perception/geometry.py`, test it
   in `perception/tests/` with `synthetic.render_sphere_view`, and tie the script's torch
   head to it by the standing equivalence assert — a test on a copy covers nothing that trains.
2. **Name the seeds**: 20260901 / 20260902 / 20260903, same three for both heads.
3. D1c text: "2.1x on top of the offset fix (1.9x alone)" — it is echoed verbatim.
4. Pre-register head (b)'s PARTIAL-frame loss noise: the mask-free 1-px disk returns a
   near occluder's depth and nothing learnable on the route can correct it (~18 % of train
   frames by design; eval is CLEAR-only; the PARTIAL spot-checks will show it).
5. Context line: stored depth is float16 — half-spacing 0.12 / 0.24 / 0.49 mm below
   0.5 m / 0.5-1 m / 1-2 m; already inside the 0.524 mm GT floor.

Wall-clock at the measured 50.7 ms/step: ~36 min total. Decision rule kept as written;
the report's non-overlap check covers med and p95 on test and OOD.
