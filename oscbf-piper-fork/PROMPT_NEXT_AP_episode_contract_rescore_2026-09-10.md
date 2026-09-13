# TASK — AP RL: freeze the episode contract and rescore existing baselines

Date: 2026-09-10.

Execute this bounded CPU-only task before the existing Prompt A or Prompt B. Produce the contract, offline scorer, tests, results, and handoff. Stop there.

## 1. Objective and scope

Establish what circle, D4 (`memory`), and oracle achieve when RECOVER ends at its **first `(p)` stop or 300 control steps**, with **correct-stop@300 as the primary endpoint**.

The current baseline harness allows re-entry, overwrites some stop records, and continues collecting events beyond the drive budget. Its historical success numbers cannot be used unchanged for a first-stop-terminal RL environment.

Use existing saved arrays only. Do not launch Isaac, rendering, hardware, dataset generation, student training, PPO, or new baseline simulations. Do not change the controller, driver behavior, student, adapter, `(p)` predicate, or historical aggregators. The live terminal wrapper and statistical-tool repair belong to subsequent tasks.

Work in the `isaac_so_arm101` project in the available checkout. Inspect applicable repository instructions, HEAD, and worktree state first. Preserve unrelated modifications and untracked files. Use new, clearly named artifacts; do not overwrite historical results or pre-registrations.

## 2. Read before implementing

Read these project documents and the relevant implementation, following references only where necessary:

- `HANDOFF_STEP64_stage0_k1_direct_baselines_2026-09-09.md`
- `HANDOFF_STEP65_stage0b_2026-09-09.md`
- `HANDOFF_STEP66_prompt_review_2026-09-09.md`
- `HANDOFF_STEP67_ap_rl_assessment_recheck_2026-09-09.md`
- `STAGE0_PREREG_2026-09-09.md`
- `PROMPT_A_stage1_prereg_task_2026-09-09.md` and `PROMPT_B_mainset_dataset_task_2026-09-09.md`, as historical plans requiring amendment, not instructions to execute now.
- `scripts/rsl_rl/ap1_osc.py`, `aggregate_stage0_k1.py`, `run_stage0b_mixed.sh`, and the actual files used for the mixed-pool summaries.
- Sibling `oscbf-piper-fork/HANDOFF_AP_RL_assessment_2026-09-09.md` and `HANDOFF_AP_RL_recommended_next_steps_2026-09-10.md`.

This task supersedes conflicting recommendations in those documents: episode amendment comes first; frame stacking precedes recurrence; the 5 percentage-point NI margin is a candidate, not a frozen decision.

## 3. Write and version the contract before computing the new endpoint

Create a human-readable amendment and a machine-readable contract consumed by the scorer. Name the new contract `first_stop_v1`; name the historical semantics `legacy_reentry`. Record the contract SHA-256 before rescoring. This is an amendment informed by an existing-data audit, not a claim that these scenes are unseen confirmatory data.

Freeze these rules:

```text
Episode starts at direct RECOVER take-over, immediately before its first action.
Budget: at most 300 RECOVER control transitions.
Terminate at the first existing (p) stop, or at the budget boundary.

At the first stop:
    aligned true_vf >= 0.90 -> CORRECT_STOP (A)
    aligned true_vf <  0.90 -> FALSE_STOP   (B)

No stop by the budget boundary -> TIMEOUT (C).
True CLEAR alone does not terminate the episode.
No re-entry or later stop can rescue a FALSE_STOP.
No post-termination event changes an episode metric.
```

### Explicit clock and boundary convention

Use elapsed control transitions: state `s_0` is the accepted start; `s_k` is the state after `k` transitions. At each state, score the existing stop decision against truth from the observation that caused that decision. At `s_300`, evaluate the available stop decision before declaring timeout; do not execute a 301st transition. A stop at elapsed step 300 is eligible; a stop at 301 is not. Apply the same inclusive convention to the @150 diagnostics.

Verify and document the mapping from source code to stored rows. In the reviewed direct-start implementation:

- `start_state.npz['vf']` supplies truth at `s_0`.
- `ap2.npz['vf'][k-1]` supplies truth at `s_k` for `k >= 1`; these are post-action rows.
- `exited[k]` records the stop state for the decision at elapsed step `k`, before that iteration's physics step.
- Thus a stop recorded at row 300 uses truth at row 299, not row 300.

Confirm this against the current source and metadata before relying on it. In particular, blindly using `exited[:300]` would omit the eligible boundary decision. Saved post-drive rows may supply that decision, but their later physics and observations must not enter the score.

Preserve the actual `(p)` timing, thresholds, claim gating, and hold counter. Do not create a new stop predicate from ground truth or threshold `vf_hat` alone. If the saved format cannot establish a needed event unambiguously, identify the affected records and the missing evidence; do not invent a result.

### Immutable per-episode fields

Save at least:

- `first_stop_step` and `first_stop_true_vf`, restricted to the episode budget.
- `first_true_clear_step`, restricted to states up to and including termination.
- `first_correct_stop_step`: the first stop step only if that stop is correct; otherwise absent.
- `termination_step`, `termination_reason`, and `true_clear_before_or_at_termination`.
- Boolean `correct_stop_at_150`, `correct_stop_at_300`, `true_clear_at_150`, and `true_clear_at_300`.

Define absent-event values explicitly, e.g. nullable JSON/CSV fields and a documented NPZ sentinel. Keep full-record historical events in separately prefixed `legacy_*` fields, never in the immutable episode fields.

For @150, ask whether the event occurred by `min(150, termination_step)` in the same episode; do not start a different episode or permit a later rescue. Count CLEAR at the accepted start if present and audit those cases. A first false stop remains B even if CLEAR occurred earlier. A no-stop episode remains C even if it reached CLEAR. Non-finite truth at a required scoring state is a data-integrity problem, not an automatic B or C.

## 4. Rescore the fixed mixed-pool population

Primary input population:

```text
p3_results/stage0b/k1_mixed/{circle,memory,oracle}_seed{12345,12346,12347}
```

Expect nine cells, 128 environments each, giving **384 scene cases per driver**. Use `(scene_seed, env_id)` as the pairing key, after checking available provenance. Do not pool the three drivers as 1,152 independent scenes. Do not mix in A/A repeats, handoff, stress, creep, or the unstratified `stage0/k1_direct` population.

Validate cell configuration, dimensions, timing, start acceptance, and the saved start/target information used to establish matching. Save a manifest of input paths, hashes, source revision, configuration, contract version, and scorer version. Leaf geometry is not fully archived in these cells: state exactly what pairing can be checked from saved data and what cannot. Do not claim bit-identical reconstructed scenes from seeds alone.

Recover the first stop from the chronological stop-state trace, not the final `exit_step` scalar, which may have been overwritten after re-entry. Cross-check with available action/hold logs and source semantics. Account explicitly for any possibility of a same-iteration stop/re-entry hiding an event. Do not infer first stops naively from post-stop adapter counters that were reset by the harness.

Offline truncation uses each driver's recorded trajectory prefix through its first terminal event. Label it **offline rescoring of existing trajectories**. It does not demonstrate that a newly implemented live wrapper resets correctly or reproduces these trajectories.

Keep all planned scenes in the accounting. Do not exclude difficult scenes, low-range starts, or scenes where the nearest-CLEAR probe found nothing. Missing/corrupt evidence must be reported as unresolved with affected IDs; never silently reduce the denominator or count unknown outcomes as failures.

## 5. Required reports

For each seed and pooled across the three scene seeds, report integer numerator/denominator and percentage for:

1. **Primary:** correct-stop@300.
2. **Secondary:** true-CLEAR@300, correct-stop@150, true-CLEAR@150, false-stop rate@300, and timeout rate@300.
3. Diagnostics: CLEAR without a correct stop, time to first CLEAR, time to correct stop, and CLEAR-to-correct-stop delay. State the conditioning population for every timing statistic; use the saved control `dt` for seconds.

Show the A/B/C counts and enforce `A + B + C = N` for fully reconstructable cells. Report incomplete cells explicitly rather than asserting this partition when outcomes are unknown.

Provide a side-by-side historical/new table. Preserve historical rates under `legacy_reentry`, reproducing the historical definitions exactly rather than silently fixing them. Separately quantify first versus final stop differences, re-entry, stops beyond the budget, and CLEAR first reached after the new terminal boundary. Explain why historical and new numbers differ.

Useful historical audit anchors, **not acceptance targets for the new primary endpoint**:

| Quantity, mixed pool | circle | memory / D4 | oracle |
|---|---:|---:|---:|
| Legacy true CLEAR@150 | 180/384 | 197/384 | 207/384 |
| Legacy true CLEAR@300 | 227/384 | 264/384 | 260/384 |
| Previously audited true CLEAR@300 before first-stop termination | 210/384 | 240/384 | 233/384 |

**D4's 240/384 = 62.5% is a true-CLEAR diagnostic, not an established correct-stop rate. Compute correct-stop afresh.** Check the previous audit's exact timing against the explicit convention here. Investigate and document any boundary-related difference rather than coercing the new scorer to match these anchors.

Include descriptive paired 2x2 counts and percentage-point differences for memory versus circle and oracle versus memory on the new primary endpoint. Match scenes explicitly. Do not attach the defective historical conditional CI, make a significance/NI decision, or treat these differences as a policy-adoption result.

## 6. Meaningful CPU tests

Implement a small reusable scorer with no Isaac/CUDA import dependency and synthetic tests that establish:

- First correct stop is A; first false stop is B even if later CLEAR/re-entry/correct stops appear.
- CLEAR followed by loss of visibility and a false stop is B while its CLEAR diagnostic remains true.
- CLEAR without any stop is C; no CLEAR and no stop is also C.
- Exact threshold behavior at 0.90 and below.
- Correct accepted-start and pre-/post-action truth alignment; include a fixture where using the adjacent row would reverse the stop classification.
- Boundaries at elapsed steps 149, 150, 151, 299, 300, and 301, including first CLEAR at 300.
- Overwritten final `exit_step` cannot change the recovered first event.
- Appending or mutating post-terminal records cannot change any `first_stop_v1` episode metric.
- Invalid lengths, missing required boundary evidence, duplicate pairing IDs, and non-finite required truth produce explicit integrity failures.
- Correct-stop implies true CLEAR by the same horizon; A/B/C partition complete fixtures; missing-event serialization round-trips correctly.

Run these tests before the data report. Then verify the fixed-cell accounting, input immutability, and historical audit anchors. Report exact commands and results. No broad unrelated test campaign is required.

## 7. Margin amendment and deferred decisions

After reconstructing correct-stop@300, write a short operational margin memo anchored to that endpoint. Keep **5 percentage points unpinned**. Explain the tolerated loss in usable stopped views: 5 pp corresponds to an expected 5 additional failures per 100 episodes, or 19.2 per 384. State what operational evidence would justify accepting that loss; baseline percentages alone cannot establish acceptability.

Compare the candidate margin descriptively with the newly measured oracle–D4 gap, without assuming its old size or sign persists. State that an NI margin is an operational tolerance, not a claim of numerical equivalence or equal optimality. Do not select a margin to make an observed comparison pass.

Record the next task's requirements without implementing them here:

- A validated paired risk-difference interval/test; retain the old interval only as `legacy_conditional_ci`. Zero observed discordance must not be reported as zero population uncertainty.
- Separate training seeds, evaluation scene seeds, and repeated renders of the same scenes. The three A/A pairings share scenes/runs.
- Remove `1536*d` as a decision rule; any later evaluation plan needs a justified power target or a fixed maximum budget with a specified analysis procedure.
- Rename/document `exec_over_cmd` as `wall_projection_ratio` or `proj_over_raw_cmd`, preserving its command-over-command meaning. Measured camera displacement would be a distinct feature.
- Resolve non-claim `vf_hat` and clipping semantics; establish online/offline observation equivalence; use frame stacking first. Recurrence is a later named hypothesis.

Keep the eventual claim bounded to **learned viewpoint recovery from deployable actor observations, under a privileged geometric pointing executor**.

## 8. Deliverables and stopping point

Create clearly named new files in the project following its conventions:

1. Episode-contract amendment in Markdown and machine-readable form.
2. Pure CPU scoring module/CLI and synthetic tests.
3. A new result directory containing input manifest, per-environment outcomes, per-seed/pooled summaries, historical comparison, and paired descriptive counts.
4. Operational NI-margin memo, explicitly marking unresolved decisions.
5. A new handoff with the actual primary/secondary results, accounting and timing evidence, exact reproduction commands, tests, limitations, and next task.

The handoff must say whether all 384 cases per driver were reconstructable. A fully reproducible scorer and report is the completion criterion; favorable policy rankings are not. If reconstruction fails for some cases, complete unaffected work and identify the smallest missing evidence needed, without launching replacement experiments.

End with this task sequence, preserving the dependencies:

1. This CPU episode-contract amendment and rescoring.
2. Statistical-tool and observation-contract repair.
3. AP training-environment build without optimization: registered K=1 task, frame stack, 2-D action, reward/termination plumbing, asynchronous reset tests, and common scripted/policy wrapper.
4. Dataset-generator amendment and both small gates: unchanged historical sphere pilot regression gate, then a new AP-design gate with leaves + spheres + clear cases, dense [0.15, 1.00] m and sparse (1.00, 1.20] m coverage, clipping, cone/image mismatch, LD-1, near-CLEAR boundaries, and AP occupancy. Synthetic coverage below 0.30 m does not establish real ZED usability there.
5. Only after both dataset gates: generate the main set, train/accept/freeze the final student, and establish comparator baselines with that student and the exact episode contract.
6. Only then execute a separately specified PPO experiment.

Do not execute steps 2–6 in this task. Do not rewrite the old prompts wholesale. Finish with links to the concrete artifacts and a concise recommendation for the next execution prompt.
