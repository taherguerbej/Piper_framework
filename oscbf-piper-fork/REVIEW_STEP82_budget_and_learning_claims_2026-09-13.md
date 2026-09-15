# Review of STEP82 — budget, stop failures, and the next experiment

Reviewed 2026-09-13 against STEP82, the stored Phase A F1/F5 reports and F1 per-episode CSV, the student adapter, and the installed RSL-RL PPO/return computation. No training, validation, thresholds, or pinned experiment files changed.

My assessment: investigating perception and the motion budget is worthwhile. The evidence does not justify a 7.6 percentage-point ceiling on RL, or the conclusion that better driving cannot help. Correct these interpretations before using the handoff to decide the remaining training budget.

## Findings that change the interpretation

### 1. The observed comparator gap is not a ceiling

Memory achieved 178/384 correct stops versus circle's 149/384: a 7.55-point observed improvement. Neither memory nor the privileged oracle has been demonstrated to be an optimal policy under the action and observation contract. Their scores therefore do not upper-bound what another policy can achieve.

A driver can potentially influence both finding a clear view and maintaining a centered, claimable view long enough to satisfy the stop. Whether this actor has the observations and control authority to learn that behavior remains an experimental question. The first training seed plateaued; official validation is still pending.

### 2. Similar failure counts do not establish driver independence

I joined the stored F1 CLEAR-but-TIMEOUT rows by `(scene_seed, env_id)`:

| Drivers | Counts | Shared failing scenes | Unique to first / second |
|---|---:|---:|---:|
| circle / memory | 56 / 55 | 35 | 21 / 20 |
| circle / oracle | 56 / 56 | 28 | 28 / 28 |
| memory / oracle | 55 / 56 | 36 | 19 / 20 |

Half of circle's and oracle's clear-view timeouts differ despite equal totals. This does not isolate a causal mechanism, but it directly undermines the claim that these failures form a fixed, driver-independent loss. STEP82 also says 56 on every driver despite correctly listing memory's 55 later.

### 3. “No claim” is not equivalent to low confidence

The adapter requires confidence, image border margin, and FK clearance for the final claim. F1 already attributes failures to these individual conjuncts. For memory's 7,650 true-clear decisions in timeout episodes:

| First failing conjunct | Decisions |
|---|---:|
| Confidence below LIVE or claim threshold | 2,308 |
| Border margin | 1,144 |
| FK clearance | 1,077 |
| Upper visibility gate | 2,285 |
| Lower visibility gate | 311 |
| All stop conditions satisfied on that decision | 525 |

Low confidence accounts for about 30% of these decisions under the ordered attribution, not all of the roughly 59% without a claim. Several conjuncts can fail simultaneously; this table is not an estimate of the benefit from fixing one gate. Centering and occlusion geometry deserve investigation alongside confidence calibration.

The longest accepted runs have medians 1, 2, and 1.5 decisions for circle, memory, and oracle; their maximum is 9 for every driver. STEP82's “longest ... 1–2” needs the word *median*. Some episodes came close to the required 10.

### 4. The critic argument does not establish action irrelevance

PPO's logged value loss compares values with per-transition GAE return targets, with optional value clipping. An episode-return variance is a different quantity. Dividing the reported loss by that variance does not establish explained variance.

Compute explained variance using aligned predictions and targets: `1 - Var(target - prediction) / Var(target)`, specifying the samples and checkpoint. Even a correctly measured 0.98 would not imply that actions explain at most 2% of outcomes, nor that the start state determines the outcome. The critic sees the current state, including consequences of preceding actions.

Likewise, mean endpoint visibility gain divided by mean episode length measures average net drift. Signed improvements and losses can cancel; this does not establish reward noise or identify why learning plateaued. The discount factors quoted in STEP82 are informative, but PPO also propagates information through bootstrapped values. They do not independently diagnose credit assignment failure.

## Recommended sequence

1. **Correct and make the offline diagnosis reproducible first.** Preserve the paired failure table, report gate causes separately, and examine time to first CLEAR, time to first accepted condition, and longest accepted run. Complete the owed angular action-sensitivity/exploration analysis. Treat the causes of the plateau as hypotheses.

2. **Keep the current Phase D settings fixed.** My preferred bounded next training block remains the two remaining `wd1_wt0` seeds, followed by its registered validation and comparison with matching validation baselines. Complete the required validation readout beforehand. This establishes whether the observed plateau repeats across seeds. If choosing to halt or shrink the remaining grid after inspecting those results, record the adaptive decision explicitly; do not present it as the untouched original plan. Retain the `wd0_wt0` control if the budget permits testing whether the dense reward helps.

3. **Prepare a separate contract-v2 diagnosis.** On a development pool, compare baseline, doubled horizon alone, and doubled amplitude alone using paired scenes. Report correct stops, false stops, accepted-run duration, actual motion/tracking, and inter-arm geometry. These experiments can test whether more time or faster motion helps; oracle failures alone cannot establish that cause. Doubling commanded amplitude also changes the execution conditions and warrants the geometry checks already relevant to E0.

4. **Use offline gate sweeps as screening only.** The adapter's claim threshold affects stored range and subsequent observation state; changing stop time changes the subsequent trajectory. Rescoring fixed traces does not generally reproduce a rollout under a new gate. Preserve valid prefixes, state counterfactual assumptions, then confirm promising candidates in simulation. Use development data for tuning and reserve fresh held-out scenes for v2 evaluation.

5. **Preserve the usable-view requirement.** Do not lower true CLEAR or remove the upper gate just to raise stop rate. F5 found a substantial localization-error tail above 1.036: about 25% of all LIVE rows in that band exceeded 20 mm error, with p95 around 444 mm. That is not the failure rate of a proposed revised gate, but it is evidence that the gate has a purpose. Define and validate localization, stability, and downstream v5-R reaching requirements before changing acceptance semantics.

The dedicated privileged teacher speaking the student's tangent action language remains a valid later qualification experiment; these comparator results have not established its ceiling. Keep right-arm nominal HOLD and the separate coupled safety/yielding experiment outside this Phase D diagnosis.

## Evidence

- [STEP82](../isaac_so_arm101/HANDOFF_STEP82_where_the_budget_goes_levers_sized_offline_2026-09-13.md)
- [F1 report](../isaac_so_arm101/p3_results/phaseA/F1/REPORT.md) and [per-episode rows](../isaac_so_arm101/p3_results/phaseA/F1/per_episode.csv)
- [F1 attribution code](../isaac_so_arm101/scripts/rsl_rl/phasea_f1_timeout_decomposition.py)
- [STEP73 F5 localization findings](../isaac_so_arm101/HANDOFF_STEP73_phase_a_design_and_cpu_build_2026-09-12.md)
- [Student adapter](../isaac_so_arm101/scripts/rsl_rl/v5s_student_adapter.py)
- [Installed PPO](../isaac_so_arm101/.venv/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py) and [return computation](../isaac_so_arm101/.venv/lib/python3.11/site-packages/rsl_rl/storage/rollout_storage.py)
