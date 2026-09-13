# AP RL handoff — Stage-0 results and prepared-prompt assessment

Date: 2026-09-09. Reviewed repository HEAD: `d016a3bfd`.

This is an assessment, not a new experimental pre-registration. Recommendations below are proposed amendments; they do not override operator decisions or frozen contracts. No code was changed, no training or GPU cells were launched, and no historical measurements were rewritten during this review.

This file lives in `oscbf-piper-fork`, the currently writable workspace. The active AP implementation, results and prompts are in `/mnt/data/isaac_so_arm101`.

## 1. Decision summary

The evidence supports testing this question:

> Can a learned recovery policy using deployable observations achieve useful performance relative to D4, on matched scenes and through the same executor and stop?

It does **not** establish that D4 is optimal, that the measured oracle is a true upper bound, or that RL cannot work.

Stage-0 has progressed beyond the initial no-op gate: direct starts, a mixed sampler, baseline runs and an offline observation contract exist. A trainable AP task does not yet exist according to STEP66's inventory.

Before training, resolve two critical issues:

1. The saved baselines permit re-entry after stopping and continue beyond the drive budget. They are not equivalent to episodes terminating at the first false stop.
2. The existing paired comparison's confidence interval must not be promoted unchanged into a non-inferiority instrument.

Prompt B also needs explicit leaf coverage and a range decision before its 150k generation. These are dataset-content issues, not reasons to redesign the controller.

## 2. Sources and precedence

Read and checked:

- [STEP64: direct-start baselines](/mnt/data/isaac_so_arm101/HANDOFF_STEP64_stage0_k1_direct_baselines_2026-09-09.md)
- [STEP65: Stage-0b](/mnt/data/isaac_so_arm101/HANDOFF_STEP65_stage0b_2026-09-09.md)
- [STEP66: prompt review](/mnt/data/isaac_so_arm101/HANDOFF_STEP66_prompt_review_2026-09-09.md)
- [Prompt A: pre-registration and yardstick](/mnt/data/isaac_so_arm101/PROMPT_A_stage1_prereg_task_2026-09-09.md)
- [Prompt B: main-set generation](/mnt/data/isaac_so_arm101/PROMPT_B_mainset_dataset_task_2026-09-09.md)
- [Earlier Stage-1 draft](/mnt/data/isaac_so_arm101/STAGE1_PROMPT_2026-09-09.md)
- [Stage-0 pre-registration](/mnt/data/isaac_so_arm101/STAGE0_PREREG_2026-09-09.md)

STEP66 says Prompt A supersedes the earlier Stage-1 draft where they disagree. This assessment reviews A and B as prepared instructions; it does not execute them.

Relevant implementation:

- `scripts/rsl_rl/ap1_osc.py`
- `scripts/rsl_rl/ap1_common.py`
- `scripts/rsl_rl/v5s_student_adapter.py`
- `scripts/rsl_rl/aggregate_stage0_k1.py`
- `scripts/rsl_rl/stage0b_paired_drivers.py`
- `scripts/rsl_rl/rl_ap_obs_spec_v0.py`
- `scripts/rsl_rl/stage0_obs_contract_test.py`
- `scripts/rsl_rl/run_stage0b_mixed.sh`
- `scripts/vision/p3_isaac_batched.py`

Paths above are relative to `/mnt/data/isaac_so_arm101`.

## 3. Results independently checked from saved arrays

Source: `p3_results/stage0b/k1_mixed/{circle,memory,oracle}_seed{12345,12346,12347}/ap2.npz`.

These are **true CLEAR reached** rates, using `true_exit_step`, not correct-stop rates.

| Driver | True CLEAR by 150 | True CLEAR by 300 |
|---|---:|---:|
| Circle | 180/384 = 46.9% | 227/384 = 59.1% |
| D4 memory | 197/384 = 51.3% | 264/384 = 68.8% |
| Oracle | 207/384 = 53.9% | 260/384 = 67.7% |

Oracle versus memory at 300:

- Both succeed: 247.
- Oracle only: 13.
- Memory only: 17.
- Neither: 107.
- Net oracle advantage: −4 episodes; exact McNemar p = 0.5846647.

Memory gains 37 successes over circle on this pool. Oracle versus memory remains unresolved. Failure to reject equality is not proof of equivalence, nor proof that the task has no learnable headroom.

On the current unstratified direct-start files, true CLEAR@300 counts are circle 216, memory 258, oracle 265. STEP64's earlier table gives slightly different memory/oracle values; STEP65 uses the later +7 paired result. Preserve batch provenance instead of treating every historical table as the same immutable measurement.

### Progress reported in the handoffs

- STEP63/64: deterministic sweep no-op gate passed 84 comparisons. This validates that route; it does not exercise the student adapter in the loop.
- STEP65: the mixed sampler restores some wall-adjacent starts; achieved executable fraction p10/p50/p90 is approximately 0.69/1.00/1.00.
- Memory beats circle on both tested samplers; oracle versus memory is unresolved on both.
- STALL v0 is acknowledged as impossible at the frozen amplitude: its command threshold is 20 mm/s versus the actual nominal command of 13.99 mm/s.
- Right-arm commands are constant, but measured joints drift. STEP65 reports an observed maximum of about 0.059 rad and early onset. This is an observed sample maximum, not a guaranteed future bound or a proof of collision-free operation.

### Do not overinterpret the instruments

The nearest-CLEAR probe samples a restricted family of camera poses. Some scenes it marks as having no CLEAR viewpoint within 14 cm nevertheless succeed in rollouts. Treat it as a probe result, not a certificate of unreachability.

The oracle is a local probing strategy, not an optimal planner. Its score cannot be called the entire available headroom for RL.

## 4. Critical mismatch: baseline episodes versus proposed RL episodes

**Verified in code and data.** The current harness:

- Sets an `exited` flag on a stop and freezes a joint target.
- Can clear that flag through re-entry hysteresis while drive budget remains.
- Continues recording true CLEAR after stops.
- Runs 300 drive steps plus 60 post steps in the mixed baseline launcher.
- Can overwrite `exit_step` when an environment stops again.

The aggregator classifies stops across the full recorded window, including after step 300. Consequently, its A/B buckets are not necessarily first-event, 300-step terminal outcomes.

Independent reconstruction from the saved `exited` transitions found that the following scenes first reached true CLEAR **after their first false stop**, within the 300-step horizon:

| Driver | Scenes |
|---|---:|
| Circle | 17/384 |
| Memory | 24/384 |
| Oracle | 27/384 |

This directly contradicts reading these runs as first-false-stop-terminal episodes. It also means the 68.8% D4 true-CLEAR figure cannot be transferred unchanged to that new episode definition.

Proposed amendment:

1. Specify whether the RL episode ends at the first stop or includes hold/re-entry.
2. Apply the same contract to D4, circle, oracle and learned-policy evaluation.
3. Record immutable first-stop time, aligned truth at that stop, first true-CLEAR time, and subsequent stop/re-entry events separately.
4. Report true recovery and correct-stop recovery separately at 150 and 300.
5. Exclude post-terminal/post-budget events from the episode score; retain them as diagnostics if wanted.
6. Define reward assignment and simultaneous-event precedence explicitly.

Use explicit frame IDs for alignment. Do not assume every buffer has identical indexing just because the stop reads the preceding observation.

## 5. Prompt A: statistical amendments required

### Existing confidence interval

`stage0b_paired_drivers.py` computes a Clopper–Pearson interval for the probability that A wins **conditional on a discordance**, then multiplies it by the observed discordance count to express a difference in episodes. It returns `[0,0]` when no discordance is observed.

That transformation does not include uncertainty in the population frequency of discordance. It must not be treated as a validated confidence interval for the population difference in success probabilities.

Keep the exact McNemar equality-test p-value. For non-inferiority against −5 percentage points, use a validated paired risk-difference interval/test with documented assumptions. The conditional test and the population effect interval are distinct problems: [Fay and Lumbard, matched-pair difference intervals](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/).

Amend A13: reproduce historical counts and p-values; reproduce historical intervals only as a named legacy calculation. A corrected interval must be allowed to differ with an explanation.

### A/A interpretation

Zero observed discordance does not establish a zero population churn rate. Also, the script pools all three pairwise comparisons among three repeats of the same 128 scenes. Those pairs share runs and scenes; they are not 384 independent scene pairs.

Report the observed repeated-run outcomes and their dependence honestly. Do not use `[0,0]` as proof that uncertainty has disappeared.

### Training randomness and sample size

Distinguish:

- Training seeds: independently trained policies.
- Scene seeds: evaluation problems sampled for each policy.
- Repeat evaluations: render/execution variability for a fixed policy and scene set.

Adding evaluation scenes does not substitute for independent training runs. This distinction matters in few-run RL evaluation: [Agarwal et al., statistical uncertainty in deep RL](https://agarwl.github.io/rliable/).

The proposed `1536*d` formula is approximately a CI-width calculation at zero effect, not a guarantee of statistical power. The “~18 seeds” estimate also depends on the observed effect persisting. Neither is a universal resolution limit.

Pre-register the estimand, training/evaluation split, confidence procedure, maximum evaluation budget, and any sequential decision rule. Merely pre-writing an escalation rule does not establish its coverage.

## 6. Prompt A: observation and causal interpretation

### Verified contract mismatches

`RL_AP_OBS_SPEC_V0` is 15 dimensions, currently assembled offline.

1. `vf_hat` documentation says zero on non-claim frames. The implementation retains finite values. In `stage0b/k1_mixed/memory_seed12345`, **13,008 non-claim frames have positive finite vf_hat**.
2. `exec_over_cmd` uses `v_exec/v_cmd`, where `v_exec` is the wall-projected task command. It is not actual camera displacement divided by time.

Decide the intended meaning, version it, and make both assemblers and tests implement it. Matching online to offline is insufficient if both implement a misleading contract.

The existing AST test checks literal array keys read through selected variable names. It is a useful regression guard, not a proof against all indirect privileged information flow.

### Learnability and memory

D4 uses roughly 30 steps of executed displacement and visibility changes. V0 contains previous action but no comparable movement history, joint configuration or joint-margin fields. Explicitly decide whether RL receives recurrent memory or an observation history. Otherwise a failure could reflect insufficient state/history rather than a failure of RL optimization.

The existing executor still points at privileged target geometry and constructs its tangent basis from that geometry. Removing privileged actor inputs does not make the complete control loop deployable. Preserve this experimental limitation explicitly.

### Privileged controls

The full-information control is more informative than a vf_hat-only replacement, but define every field: confidence, claim, claim counter, source flags and latch semantics as well as bearing/range/vf. Keep the real stop's state separate from policy-only privileged fields.

Use narrower interpretations:

- Full-information policy succeeds while deployable-observation policy fails: evidence that the information package matters under the tested training setup.
- Both fail: learning/representation/optimization/implementation remain possible limitations; this does not prove observation is irrelevant or RL cannot solve the task.
- Removing one field without a performance loss does not prove the underlying information is unnecessary; other fields may encode it redundantly.

## 7. Prompt A: execution and scope contradictions

- A forbids GPU/training, but A6b requests training one policy for cost measurement. Move that run to the later infrastructure/training task.
- A0 explicitly postpones the environment build. Its completion therefore cannot make a training launch mechanical.
- A12b requires actual saved leaf geometry, which old cells lack. Add logging for future cells. Historical cells cannot pass a strict missing-geometry assertion; use a separately labelled legacy validation or prospective regeneration, never fabricated metadata.
- Preserve a bounded reward-selection budget and separate validation scenes from final test scenes.
- State the primary endpoint before justifying a 5 pp operational margin. Non-inferiority on “ever CLEAR” does not by itself demonstrate comparable correct-stop or downstream throughput.
- Prompt A completion is not sufficient for launch. Prompt B completion is not sufficient either: B does not train or freeze the student.

## 8. Prompt B: dataset amendments before 150k generation

### Leaf coverage is missing

**Verified in the named generator.** `p3_isaac_batched.py` currently spawns sphere occluders and has no leaf-occluder CLI option. Prompt B's command could produce a main set with none of the leaf distribution that motivated AP-specific perception retraining.

Specify a leaf/sphere/no-occluder design explicitly, with realised counts and held-out coverage. Preserve the pilot-design gate as its own comparison; do not change that gate's design silently.

### Near-range coverage remains incomplete

STEP66 correctly identifies the sub-0.30 m coverage gap. Extending the dense band to 0.20 m is only a partial fix: **32 of 384 unique mixed-pool starts are below 0.20 m**, counted using one driver's matched scene set.

Decide whether to cover the measured 0.15–0.20 m region or exclude it from the AP operating distribution. Exclusion changes the task and requires regenerated baselines. Simulated coverage does not establish real ZED depth availability there; the hardware question remains separate.

### Rare cases need coverage requirements

Before generation, specify minimum sample counts/coverage for:

- Edge-clipped targets.
- Targets inside the pointing cone but outside the rectangular image.
- Robot self-occlusion with LD-1 labels.
- Leaf occlusion and near-CLEAR boundary cases relevant to false stops.
- The measured AP range and bearing distribution.

“Report the fraction” alone permits a large dataset with too few examples of the failures it is intended to fix. Keep related frames from the same generated episode/scene grouped consistently when splitting data, and record split identities.

In addition to pilot gates, evaluate the eventual student on a frozen AP scene/trajectory set. The mixed-pool observation table describes the incumbent drivers' occupancy, not an immutable distribution every learned policy must reproduce.

## 9. Safety and residuals: what remains unproven

- The AP executor does not contain the full deployment inter-arm CBF. Joint/range barriers and wall projection must not be described as inter-arm collision protection.
- Link-origin distances are not surface clearances. They cannot certify collision-free starts or rule contact out as a drift mechanism.
- The observed 0.059 rad right-arm drift is a known empirical residual, not proof of a bitwise-static physical state.
- False stops concentrate near the CLEAR threshold and the signal over-reads there. That supports a boundary-miscalibration description, not the blanket claim “not a perception failure.” Some causal explanations remain unseparated, as STEP65 itself records.
- Do not introduce controller or stop changes implicitly while fixing reporting. Any such experiment needs its own scope and comparison.

## 10. Recommended next sequence

1. Amend Prompt A's episode semantics, primary endpoint, statistical procedure, seed definitions and causal interpretations.
2. Repair/version observation semantics; build the online/offline equivalence and timing tests.
3. Amend Prompt B's leaf and range coverage. Run the pilot-design smoke/gate before the 150k generation.
4. Build the AP training environment as a separate task; verify reset isolation, first-action ownership, terminal masking, reward timing, and preservation of the frozen executor/stop routes.
5. Generate the main set, train/accept the student in a separate task, then freeze the adapter and compare its AP distributions.
6. Rescore or rerun all baselines with that student and the exact RL episode contract.
7. Run the bounded RL experiment, keeping reward selection separate from final evaluation.

Dependency chain:

`dataset -> student training/acceptance -> adapter freeze -> matched baseline evaluation -> RL comparison`

The environment build and CPU preparation can progress alongside dataset work, subject to the one-Isaac-process rule. Neither prepared prompt by itself authorizes or completes the final training launch.

## 11. Verification performed in this assessment

- Read STEP64–66 and Prompts A/B at the recorded HEAD.
- Inspected the control loop, aggregation, paired-statistic code, observation assembler/test and dataset generator.
- Read saved NPZ arrays using CPU-only Python; recomputed the mixed-pool counts, discordance table, first-false-stop timing observations, non-claim vf_hat count and sub-0.20 m start count reported above.
- Did not rerun simulation, frozen perception forward-pass tests, training, or dataset generation.

The next agent should preserve these distinctions: measured versus inferred; true recovery versus accepted recovery; projected command versus physical motion; matched scenes versus independent training runs; and historical benchmark versus the prospective RL episode contract.
