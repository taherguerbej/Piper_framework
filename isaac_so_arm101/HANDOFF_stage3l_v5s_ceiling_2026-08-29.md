# STAGE 3l — the ceiling works, the collapse happens anyway: the runaway is NOT the cause

A full-length v5-S run with the noise-std ceiling enabled, to ask whether training past 399
iterations produces a better searcher once the runaway is prevented.

**Answer: no, and the more important finding is why.** The ceiling held `d1` flat for 1100
iterations and **the collapse reproduced regardless**. Stage 3i's §4 hypothesis — that the
`left_joint2` noise runaway drives the performance collapse — is **falsified** by a clean
single-variable experiment. Meanwhile the runaway simply **moved to another dimension**.

**Recommendation: do NOT adopt. `model_399.pt` remains the standard.** The 1500-iteration
ceilinged checkpoint is worse by ~0.19 absolute in-view, a 38-sigma gap.

## 1. What ran

    RSL_RL_STD_CEILING=0.5 RSL_RL_STD_CEILING_AFTER=200 \
      python -u scripts/rsl_rl/train.py --task Isaac-Dual-Piper-Search-v5S \
      --num_envs 4096 --seed 0 --headless --max_iterations 1500 --run_name 3l_warm200

`logs/rsl_rl/dual_piper_search_v5s/2026-08-29_19-26-29_3l_warm200`, 1500 iterations, 21 min.
The run's own log carries `[noise-std] RSL_RL_STD_CEILING = 0.5 (armed from iteration 200)`,
so the setting is evidenced by the artefact, not by the launching shell's memory.

### 1.1 THE TRAP THAT COST THE FIRST ATTEMPT — a ceiling below `init_noise_std`

The first attempt (`RSL_RL_STD_CEILING=0.5` alone, no warmup) was **killed at iteration ~400
and is not a result.** `init_noise_std = 1.0` is above the ceiling, so the clamp bound on the
**first forward pass, on all six dimensions**: iteration 0 logged `d0..d5 ~ 0.493-0.497`
instead of ~0.99, and the run diverged from its seed-matched baseline immediately
(`in_view` @50: 0.3456 vs 0.0954; @406: 0.3931 vs 0.7488).

That is a **global cut to early exploration**, not an anti-runaway measure, and any
end-of-run difference would have been attributable to it rather than to the ceiling —
the same class of confound that made Stage 3j uninterpretable.

**Stage 3j never saw this because it RESUMED from `model_399`**, whose stds were already
`[0.081, 0.501, 0.129, 0.178, 0.195, 0.098]` — only `d1` was near 0.5, which is exactly what
made it surgical *there*. The "surgical, other five dims untouched" claim holds **only for a
resume from a checkpoint already below the ceiling**, and `noise_std.py` said otherwise until
this stage corrected it.

Fix, now in the module: **`RSL_RL_STD_CEILING_AFTER`** (default 0 = Stage 3j behaviour), the
iteration the clamp arms at. With `AFTER=200` the clamp is inert through the natural decay
and binds only when a dimension climbs back. Three tests pin it, including one that pins the
bad behaviour so nobody rediscovers it the hard way.

### 1.2 The experiment is single-variable, and that is measured

`Metrics/v5s/in_view_frac` is **bit-identical to the un-ceilinged baseline
`2026-08-28_14-46-16` for iterations 0-396**, first divergence at **iteration 397** — which
is where `d1` first climbs into the ceiling. Same seed, same config, everything before the
first clamp bite identical to the last float. Every difference after 397 is caused by the
clamp and nothing else.

## 2. The ceiling did its job

    d1 (left_joint2), last 100 iterations:  min 0.4897   max 0.5004     (ceiling 0.5)
    baseline d1 at the same point:          1.4979
    other dims, mean over last 100 iters:   d0 0.091  d2 0.177  d3 0.139  d4 0.354  d5 0.106

## 3. And the collapse happened anyway

`in_view_frac`, 100-iteration rolling mean:

    iter   99   0.1475
    iter  447   0.7417   <- peak
    iter  795   0.6403
    iter 1143   0.3090
    iter 1259   0.1464   <- trough
    iter 1499   0.5086   (final)

The un-ceilinged baseline peaked at 0.7613 @377 and ended at 0.3150. Same shape: a peak
around 400, a long decline, and — new here — a partial recovery. **Pinning the runaway
dimension did not prevent the decline.** Stage 3i §4's mechanism (sigma grows -> excursions
grow -> the camera is slammed across its range -> the on-policy data degrades) cannot be the
primary cause, because sigma did not grow and the decline came anyway.

### 3.1 The runaway MOVED — the automatic check caught it unprompted

The Stage 3k end-of-training check printed, with no one looking for it:

         dim     final     floor    rise
          d1    0.4996    0.3203    1.56          <- pinned by the ceiling
          d4    0.3651    0.1698    2.15  <-- RUNAWAY

With `d1` capped, **`d4` ran away instead**, and the eval confirms the mechanism: `d4`'s
RMS `|a|` rose from 0.799 (model_399) to **0.956** — it is the joint now saturating the
clip. `d4` is also the dimension that runs away in v5-R.

So the pathology is not about `left_joint2`. **The entropy bonus finds whichever clipped,
saturated dimension is available**; capping one relocates it rather than removing it. A
per-dimension ceiling treats a symptom that moves. The targeted fix remains the one Stage 3i
ranked first: penalise the RAW pre-clip action, which restores a gradient in the dead zone
for every dimension at once.

## 4. Comparison table — 3 seeds per checkpoint

`eval_v5s.py`, unchanged, defaults, 3 s settle window. Seed 12345 plus two more held-out
seeds, because a "clearly beats" decision cannot be made from point estimates.

| metric | model_399 (adopted) | 3l ceilinged model_1499 |
|---|---|---|
| in_view MOVING | **0.8135 ± 0.0039** | 0.5882 ± 0.0104 |
| in_view STATIC | **0.7853 ± 0.0052** | 0.5989 ± 0.0244 |
| gate ratio | **1.0359 ± 0.0024** (3/3 PASS) | 0.9834 ± 0.0310 (**2/3 pass, 1 FAIL at 0.9402**) |
| bearing mean MOV / STA | **31.96 / 34.26** | 54.81 / 53.92 |
| RMS abs action per joint | 0.612 **0.998** 0.634 0.786 0.799 0.276 | 0.751 0.984 0.878 0.804 **0.956** 0.748 |
| min inter-arm distance | 0.0577 | 0.0572 |

Per-seed: `p05_results/v5s/3l/{new,std}_s{12345,777,4242}/v5s_gate.json`. The standard's
seed-12345 row reproduces the recorded 0.8081 / 0.7786 / 1.0379 exactly, confirming the eval
path is unchanged.

### 4.1 First variance figure this project has had

* A **healthy** policy evaluates very tightly: `model_399` sd 0.0039 (moving), 0.0052
  (static), **0.0024 on the gate ratio**. Past single-seed comparisons between healthy
  checkpoints were therefore more trustworthy than they looked.
* A **degraded** policy does not: the 3l checkpoint's ratio sd is 0.0310, **13x larger**,
  and the gate verdict itself flips with the seed — 1.0114 and 0.9985 PASS, 0.9402 FAIL.
  **A marginal gate result must not be decided on one seed.** Stage 3e's 0.9199 FAIL was a
  single-seed verdict on exactly such a degraded policy.

## 5. Continuation rule — pre-registered, and it says stop

Rule fixed before any data: continue +500 iterations only if the best 100-iteration rolling
mean in the last 300 iterations beats the best earlier rolling mean by >= 2%.

    best in last 300 iters   0.5086
    best earlier             0.7418   ->  -31.44%     VERDICT: ASYMPTOTE, stop

1050 iterations past the peak never returned to it. The final rolling mean is rising
(0.1464 @1259 -> 0.5086 @1499), so a further +500 would likely keep oscillating — but
oscillating *below* a peak reached at iteration 447. There is no room for improvement to
chase; **400 iterations remains the best point on this curve.**

## 6. Recommendation

**No change. Keep `model_399.pt` and `DualPiperV5SStandardPPORunnerCfg` exactly as adopted
in Stage 3h.** Nothing here was overwritten or re-registered.

Longer training does not help this searcher, and now we know it is not the noise runaway
holding it back — the decline survives a working ceiling. What the collapse *is* remains
open, and is now a narrower question: whatever it is, it is not exploration-noise growth.
Candidates untouched here: the adaptive LR schedule thrashing across a 300x range over the
same window (3i §4), and the saturation itself.

## 7. Scope

* No change to the shipped checkpoint, the standard cfg, any env cfg, reward, action space
  or registration. Nothing committed.
* Added: `RSL_RL_STD_CEILING_AFTER` + 3 tests (33 pass), this handoff,
  `p05_results/v5s/3l/` (6 eval JSONs), one run dir (`_3l_warm200`).
* Deleted: the aborted first attempt (`2026-08-29_19-18-32_3l_ceiling`, ~400 iterations),
  once S1.1 recorded its numbers.
* Stage 3h S3.1/S3.2/S3.3 (saturation, near-contact, the pinned-metric split) untouched.
