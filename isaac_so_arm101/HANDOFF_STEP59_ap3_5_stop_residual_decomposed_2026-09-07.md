# STEP 59 — AP-3.5: decomposing the 0.071 stop residual. Attribution and sizing only; no fix proposed.

Branch `dev/hw-mainset`, REST, A_max = 0.30, K = 3, joint hold + hysteresis, w_r = 1, a3 not emitted,
(p) = claim gate + upper gate 1.036, frozen spec `PERCEPTION_SPEC_V1`. No policy, no retraining. Entirely
offline on the EXISTING deployable planner cells — no GPU was needed; every field was already logged.

## 0. The two commits

| | hash | what |
|---|---|---|
| (1) | **`301cd4c6d`** | AP-3.1/3.2/3.3/3.4 tooling, aggregators, run scripts, result JSONs + .md tables, HANDOFF_STEP55–58 (109 files) |
| (2) | **`68a7027fb`** | the spec freeze ALONE: `PERCEPTION_SPEC_V1.{json,md}`, the contract reference, `perception_spec_v1.py`, `perception_contract_test.py`, the .gitignore exception (7 files) |

`47f73edbe` from the previous session had bundled the freeze WITH AP-3.4, which would not have been
revertable independently. It was local and unpushed, so it was split into the two commits above; the
resulting tree is a strict superset (`git diff --name-status 47f73edbe HEAD` = additions only, 0
non-additions), and the old commit remains in the reflog. Independence was verified, not assumed:
`git revert --no-commit 68a7027fb` applies cleanly on its own.

Staged-list safety: **0 `.pt`, 0 `.npz` beyond the 46 KB contract reference, 0 dataset paths.** Largest
staged blob 94 KB (`ap1_osc.py`). Per-cell `.npz` payloads and ~500 KB logs excluded; each cell's
`ap1_osc.json` (its exact config and metrics) is in.

Contract test, post-commit:

```
CONTRACT OK — 1800 frames across 5 sets reproduce u, v, c_hat, n_fp_hat, vf_hat to < 1e-05;
n_red, claim, live and all 5 hashes exactly
```

## 1. THE STRUCTURAL FACT that reframes the brief

The TRUE exit is a **single frame** at analytic vf ≥ 0.90 — `ap1_osc.py:828`,
`true_new = (~true_exited) & (vf_prev >= exit_vf)` — with **no consecutive-step requirement**, and
`aggregate_ap3_f.pooled` scores success on it. Three consequences, all verified in the logs:

* an env whose true vf ever reaches 0.90 during the drive is **already a success**, stop or no stop;
* a stop that **never fires costs nothing** — the drive simply runs its full 300 steps;
* **the stop can only cost success by firing EARLY** and freezing the arm short of CLEAR.

The cross-tab, 72 PARTIAL starts pooled:

| | envs | success | fail |
|---|---|---|---|
| stopped | 42 | 35 | **7** |
| never stopped | 30 | 4 | 26 |
| total | 72 | 39 (0.542) | 33 |

So the brief's premise — that the never-stopped population is "the 0.071's home" — **does not hold**.
The never-stops are a *detection* failure (the robot does not know it has arrived, so it never latches);
the *success* residual lives entirely in the early stops. Both are decomposed below, kept apart.

## 2. A.1 — the never-stopped split (n = 30)

| class | definition | envs |
|---|---|---|
| **N1** | true vf never reached 0.90 — the drive genuinely never got there | **26** |
| **N2** | true vf ≥ 0.90 for ≥ 10 consecutive, stop silent | **4** |
| **N3** | reached 0.90 but never for 10 consecutive | **0** |

**N1 dominates at 26/30.** These count against the driver and the reachable-set residual, not the stop.
**N3 is empty** — the hold-10 requirement is never the binding constraint here. All 4 N2 envs already
succeeded, so this population's cost is zero success and four missing latches.

## 3. A.2 — N2 conjunct attribution (first failing conjunct, per step, over the qualifying window)

| conjunct | steps | envs (dominant) |
|---|---|---|
| (i) claim: c_hat < T_RANGE | 103 | 1 |
| (i) claim: border / FK mask | 0 | 0 |
| (ii) vf_hat < 0.90 — the detector under-reads | 68 | 1 |
| **(iii) vf_hat > 1.036 — the upper gate excluded a true-CLEAR frame** | **154** | **2** |
| (iv) the conjunction held, but never for 10 consecutive | 62 | 0 |

**The upper gate is the largest single blocker of the N2 latches** — 154 steps, 2 of the 4 envs. That is
the measurable cost of AP-3.3's fix, and it is a *latch* cost, not a success cost. Neither the border
margin nor the FK mask blocks a single step: within (i), c_hat alone is the whole story.

**(ii) under-read distribution** (68 frames): vf_hat median **0.830**, p10 0.762, max 0.895 — 0.070 under
the bar at the median. n_red median 75, n_fp median 90 — so the numerator and the denominator are both
of ordinary size; this is a genuine shortfall of counted red pixels, not a footprint artefact.

## 4. A.3 — the stops that fired, but NOT at truly CLEAR (n = 8)

**7 fired inside the 300-step drive and truncated it; 1 fired in the post-stop window** (step ≥ 300) and
could not truncate anything.

| seed | env | stop | trunc | true vf @stop | vf_hat med | n_red | n_fp | n_fp implied by truth | r_hat/r_true | success |
|---|---|---|---|---|---|---|---|---|---|---|
| 12346 | 103 | 128 | yes | 0.755 | 0.957 | 66 | 70 | 89 | 1.003 | **no** |
| 12345 | 107 | 162 | yes | 0.800 | 0.919 | 104 | 113 | 132 | 1.004 | **no** |
| 12346 | 30 | 259 | yes | 0.877 | 0.934 | 92 | 98 | 108 | 1.000 | yes |
| 12347 | 51 | 143 | yes | 0.881 | 0.980 | 98 | 100 | 113 | 1.004 | **no** |
| 12345 | 94 | 348 | no | 0.881 | 0.961 | 102 | 106 | 117 | 1.001 | **no** |
| 12347 | 44 | 267 | yes | 0.888 | 0.929 | 252 | 274 | 287 | 1.003 | **no** |
| 12346 | 106 | 33 | yes | 0.889 | 0.980 | 73 | 75 | 82 | 1.002 | **no** |
| 12347 | 83 | 48 | yes | 0.889 | 0.929 | 92 | 99 | 104 | 1.004 | yes |

**Late-and-correct vs early-and-wrong: these are all early-and-wrong, and by the same mechanism.**
Every one fired while `0.90 ≤ vf_hat ≤ 1.036` held on claim frames — i.e. **inside** the band the upper
gate defines, so the AP-3.3 gate cannot catch any of them. The conjunct at fault is (ii)/(iii)'s signal
itself: **vf_hat over-reads**.

**The numerator/denominator split.** `vf_hat = n_red / n_fp_hat`. The numerator is the same red-pixel
count the label's own visible count uses, so the truth implies a footprint of `n_red / true_vf`:

* implied true footprint / `n_fp_hat`, median **1.101×** — the denominator is too SMALL by that factor,
  which is exactly the over-read;
* claimed range `r_hat/r_true`, median **1.003** → footprint inflation from range alone = **1.006×**.

**Range explains 5.6 % of the gap.** The over-read is in the **FOOTPRINT MODEL**, not in the claimed
range and not in the claimed point (point error 1.6–7.9 mm throughout). `vf_perenv` counts the footprint
of a sphere of radius `R_T` at the claimed point; the label counts something ~10 % larger. This is the
same shape-model exposure recorded in P0.5 (κ is sphere-only; planar faces and corners differ).

## 5. B.4 — the recoverable ceiling, with the pre-registered reading applied

| counterfactual | raw | of reachable | buys |
|---|---|---|---|
| measured deployable | 0.542 | 0.628 | — |
| every N2 env stops at its first qualifying window | 0.542 | 0.628 | **+0.000** |
| **upper bound**: no stop truncates — all 5 truncated failures recovered | 0.611 | 0.709 | **+0.069** |
| **empirical**: the privileged row, same driver, a stop that never truncates early | 0.603 | 0.699 | **+0.061** |

The N2 counterfactual buys **exactly zero**, for the structural reason in §1 — those envs are already
successes. The upper bound assumes all 5 truncated failures would have reached CLEAR on the rest of
their budget; it is a bound, not an estimate. The privileged planner row is the empirical answer to the
same counterfactual (same driver, same scene, a stop that by construction never fires before the true
exit) and lands at **+0.061 raw**.

The 7 stopped-and-failed envs decompose exactly: **5 truncating-early + 2 post-drive stops** (env 117's
true exit is at step 306, six steps past the horizon — not the stop's doing).

> **PRE-REGISTERED READING: ≥ 0.05 raw → a stop fix is the next task.**
> Both the bound (+0.069) and the empirical figure (+0.061) clear 0.05. **The stop is NOT closed.**

**And A's attribution says which conjunct to touch:** not the claim gate (border and FK block nothing),
not the hold-10 (N3 is empty), and not the upper gate for *success* (every early stop fired inside the
band). The lever is the **vf_hat denominator — the footprint model**, which reads ~10 % small at exactly
the frames where the stop fires early. Per item 5, **no fix is proposed or implemented here.**

Note the tension the next task must price: the upper gate costs 154 steps and 2 of 4 latches in N2
(§3) while catching none of the early stops (§4). Whatever is done to the denominator changes both.

## 6. Artefacts, wall-clock, scope

`p3_results/ap35/residual.{md,json}`, `scripts/rsl_rl/aggregate_ap35_residual.py`. Commits `301cd4c6d`
and `68a7027fb`.

**Wall-clock:** ~35 min end to end. **Zero GPU** — every field the decomposition needed was already in
`adapter.npz` / `ap2.npz`; no cell was re-run.

**Scope kept:** no stop change, no Stage 1, no K = 6/K = 10, no cue, no pulsed a3, no retraining,
`freeze/sim-v1` untouched.

**My own correction this step:** the brief's N1/N2/N3 framing presumes never-stops cost success. They
cannot, given the single-frame true exit. I measured the split as asked and reported it, then located
the residual where it actually is. I also first counted 8 "early stops" before separating the one that
fired after the drive had ended, and 7 "stopped-and-failed" before separating the 2 post-drive cases —
both corrected above; the ceiling uses the 5 that actually truncated.
