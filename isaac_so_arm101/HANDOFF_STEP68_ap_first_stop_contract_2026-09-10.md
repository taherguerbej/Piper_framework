# STEP68 — first-stop episode contract and CPU baseline rescoring

2026-09-10. Reviewed source HEAD: `d016a3bfdcedfb35cf584066b9699b5b41f14f33`.
Executed the bounded prompt `PROMPT_NEXT_AP_episode_contract_rescore_2026-09-10.md`.
This is offline rescoring of existing trajectories. No simulation, renderer, hardware,
dataset generation, student training, or PPO was launched. Existing experiment files,
controllers, stop behavior, historical aggregators and old prompts were preserved.

## Result

**D4 delivers a correct stopped view in 178/384 episodes (46.35%).** Its 240/384
(62.50%) true-CLEAR-before-termination rate measures a different event. All **384 cases
per driver are reconstructable**, with zero unresolved outcomes and exact A+B+C accounting.

| Driver | Correct stop @300 (primary) | True CLEAR @300 | Correct stop @150 | True CLEAR @150 | B false stop | C timeout |
|---|---:|---:|---:|---:|---:|---:|
| Circle | 149/384 (38.80%) | 210/384 (54.69%) | 114/384 (29.69%) | 169/384 (44.01%) | 36/384 (9.38%) | 199/384 (51.82%) |
| D4 memory | 178/384 (46.35%) | 240/384 (62.50%) | 119/384 (30.99%) | 186/384 (48.44%) | 52/384 (13.54%) | 154/384 (40.10%) |
| Oracle | 170/384 (44.27%) | 233/384 (60.68%) | 115/384 (29.95%) | 190/384 (49.48%) | 50/384 (13.02%) | 164/384 (42.71%) |

D4's primary per-scene-seed counts are 53, 66, 59 of 128; circle's are 43, 56, 50;
oracle's are 57, 55, 58. These are scene seeds for fixed drivers, not independently
trained policies. No uncertainty interval, significance claim or NI decision is attached.

Descriptive pairing on correct-stop@300:

| Pair (A versus B) | Both | A only | B only | Neither | A−B |
|---|---:|---:|---:|---:|---:|
| D4 versus circle | 133 | 45 | 16 | 190 | +29/384 = +7.552 pp |
| Oracle versus D4 | 143 | 27 | 35 | 179 | −8/384 = −2.083 pp |

There are 384 matched scene cases, evaluated by three drivers, not 1,152 independent
scenes. Saved starts/target coordinates match; missing leaf geometry limits the pairing
claim as described below.

## What the amendment changes

The versioned contract is [first_stop_v1](AP_EPISODE_CONTRACT_first_stop_v1.md), with
[machine-readable rules](AP_EPISODE_CONTRACT_first_stop_v1.json) and a
[pre-scoring hash record](AP_EPISODE_CONTRACT_first_stop_v1.freeze.json).
The JSON SHA-256 was recorded before the new endpoint was scored:

`7bb92613a15b73555a8260faaf3498d20c249a73ecf306220469d61b3a8caa2d`

The episode ends at the first existing `(p)` stop or 300 elapsed transitions.
At the stop, aligned true vf >=0.90 means A; below means terminal B. No stop means C,
even if the episode touched CLEAR. No re-entry or post-terminal event can rescue it.
Correct-stop@300 is primary. Immutable first-event fields use null/empty CSV cells
for absent events. Existing-data knowledge is disclosed; this is not an unseen-data
confirmatory pre-registration.

The clock is explicit: accepted start is s_0; saved `vf[k-1]` is s_k; `exited[k]`
is the pre-physics stop decision at s_k. A stop at s_300 would count before timeout,
without a 301st action. No first stop occurred exactly at 300 in this population.
One episode first reached CLEAR at 300: circle, seed 12346, env 81; it is correctly
a CLEAR-positive timeout. No accepted start was already CLEAR.

Chronological `exited` transitions establish first stops. `exit_step` is only a
cross-check of the final assignment. Source review establishes that the same iteration
cannot hide a first stop through re-entry: stopping needs vf_hat>=0.90, re-entry needs
the same signal<0.80, and adapter reset does not modify that signal between the checks.
Every recorded stop/drive trace agrees with its saved hold amplitude and final stop index.

## Historical comparison, preserved as legacy_reentry

| Driver | Legacy true CLEAR @300 | New true CLEAR @300 | Legacy full-window A/B/C/D | New first-stop A/B/C |
|---|---:|---:|---:|---:|
| Circle | 227 | 210 | 159 / 39 / 186 / 0 | 149 / 36 / 199 |
| D4 memory | 264 | 240 | 191 / 59 / 134 / 0 | 178 / 52 / 154 |
| Oracle | 260 | 233 | 176 / 55 / 153 / 0 | 170 / 50 / 164 |

The unchanged `aggregate_stage0_k1.buckets` reproduces the legacy counts for all nine
cells exactly. The earlier audit's new true-CLEAR counts also reproduce exactly under
the explicit boundary convention. Nothing was coerced to match an anchor.

| Driver | Re-entry scenes/events | Final stop overwritten | Stop events after 300 | First CLEAR after first termination, by 300 |
|---|---:|---:|---:|---:|
| Circle | 11 / 11 | 4 | 14 | 17 |
| D4 memory | 22 / 22 | 16 | 24 | 24 |
| Oracle | 19 / 19 | 13 | 13 | 27 |

Legacy metrics count events after stopping/re-entry and use final assigned stops across
the full window. The new metrics use only the prefix through the first terminal event.
This explains the definition-driven changes; it is not evidence that a driver changed.

## Assessment and recommendation

The operational gap is now clearer. Among D4's 240 CLEAR-positive episodes, **62 fail
to deliver a correct stop**: 55 time out and 7 later stop falsely. Circle has 61 such
episodes (56 timeouts, 5 false stops); oracle has 63 (56 timeouts, 7 false stops).
These categories are recoverable from `per_env.json`; they do not prove that simply
relaxing the stop would help. A briefly clear view may not persist through the stop's
claim/hold requirement. Keep stop behavior frozen during the next infrastructure work.

D4 has 52 false stops total, so 45 happen without previously reaching true CLEAR.
Of its 154 timeouts, 99 never reach CLEAR. The task therefore includes both reaching
a useful viewpoint and delivering it through the perception-dependent stop. Optimizing
ever-CLEAR alone could conceal failure on the actual handover objective.

My recommendation is to proceed with the statistical and observation repair next,
then build the common terminal environment without optimization. Keep the primary endpoint
and diagnostics together during later learning. Do not spend the next task tuning the
stop, comparing policy architectures, or interpreting the local oracle as optimal.

The [margin memo](AP_NI_MARGIN_MEMO_first_stop_v1_2026-09-10.md) leaves **5 pp unpinned**.
At D4's 46.35% primary rate, it represents about 10.8% fewer usable stopped views,
or 19.2 expected additional failures per 384. Its operational acceptability remains
unsupported by downstream costs/throughput evidence. It is larger than the absolute
2.083 pp oracle–D4 difference and cannot mean numerical equivalence or equal optimality.

## Verification and artifacts

- [CPU scoring module](scripts/rsl_rl/ap_episode_first_stop_v1.py), version 1.0.0.
- [Fixed-population CLI/report generator](scripts/rsl_rl/rescore_ap_first_stop_v1.py).
- [Synthetic tests](scripts/rsl_rl/test_ap_episode_first_stop_v1.py): **16 tests pass**,
  including boundary subcases, terminal immutability, threshold/alignment reversal,
  accepted-start truth, overwritten final stops, missing evidence, serialization,
  and invalid/duplicate pairings. Tests ran before baseline scoring.
- [Full report](p3_results/stage0c/first_stop_v1/REPORT.md), with per-seed and pooled tables.
- [Per-environment JSON](p3_results/stage0c/first_stop_v1/per_env.json) and
  [CSV](p3_results/stage0c/first_stop_v1/per_env.csv): all 1,152 driver-scene records.
- [Summary and timing data](p3_results/stage0c/first_stop_v1/summary.json) and
  [paired counts](p3_results/stage0c/first_stop_v1/paired_descriptive.json).
- [Manifest](p3_results/stage0c/first_stop_v1/manifest.json) and
  [validation](p3_results/stage0c/first_stop_v1/validation.json): input/source hashes,
  configurations, schema, provenance limits, exact accounting, and runtime.

All 65 hashed input/source/artifact files were unchanged during the verified staging
run; the final run records the same immutability check with installed artifact paths.
The verified scoring/report pass took approximately 0.43 seconds of CPU wall time
before installation; final-path timing is in `validation.json`. No GPU process was used.

All saved START fields, including NaN-aware nearest-CLEAR diagnostics, and `target_root`
are array-identical across the paired drivers. Common configuration matches across
all nine cells. Achieved strata are 19/19/90 in each cell. No scenes were excluded.
Adapter shape and stop trace checks pass. The preceding ten saved hot/claim frames
were checked at 673 first stops across the full historical record. Six first stops
involve the unarchived initial adapter frame, so their complete predicate window cannot
be independently replayed from `adapter.npz`; their stop trace, hold command, and aligned
truth remain available and sufficient for outcome reconstruction.

Limits: placed leaf geometry and checkpoint bytes are not archived with the cells.
Saved labels/configurations and current source review do not provide a complete historic
build attestation. The accepted-start analytic truth is saved, but the initial adapter
frame is not in its post-action log. Offline truncation does not test live resets,
future-student behavior, or policy learning. The geometric pointing executor remains
privileged. Historical source hashes and current-worktree changes are recorded explicitly.

### Reproduce

From the `isaac_so_arm101` project root, using CPU Python with NumPy:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/rsl_rl -p test_ap_episode_first_stop_v1.py -v
PYTHONDONTWRITEBYTECODE=1 python3 scripts/rsl_rl/rescore_ap_first_stop_v1.py --project-root . --out /tmp/ap_first_stop_v1_reproduction
```

Use a fresh output path: the CLI refuses to overwrite an existing directory. JSON is
strict (no NaN), and absent events round-trip as null. A failed integrity check retains
planned IDs as unresolved; it does not silently turn them into failures or drop them.

## Remaining sequence and next prompt

1. **Completed here:** freeze `first_stop_v1` and rescore existing baselines.
2. **Next prompt:** repair the statistical tool and observation contract. Validate a
   paired risk-difference interval/test, label the old CI `legacy_conditional_ci`, handle
   A/A dependence, distinguish training/evaluation/render replicates, and remove
   `1536*d` as a decision rule. Version non-claim `vf_hat`/clipping, rename/document the
   wall-projected/raw command ratio, and establish online/offline observation equivalence.
   Specify frame stacking first; leave recurrence as a later hypothesis. No optimization.
3. Build the registered K=1 training environment without optimization: online observations
   and frame stack, 2-D action, reward timing, A/B/C termination, asynchronous vector
   resets, and the same wrapper for scripted drivers and policies. Explicitly test s_0
   observation ownership and s_300 stop-before-timeout behavior.
4. Amend the dataset generator and pass both small gates: unchanged historical sphere
   pilot regression, then a new leaves+spheres+clear AP-design gate with dense
   [0.15, 1.00] m and sparse (1.00, 1.20] m, clipping, cone/image mismatch, LD-1,
   near-CLEAR boundaries, and actual AP occupancy. Synthetic sub-0.30 m coverage does
   not establish real ZED usability there.
5. After both gates, generate the main set, train/accept/freeze the final student,
   then establish new comparator baselines using that student and this exact contract.
6. Only then run a separately specified PPO experiment.

Steps 2–6 were not executed. The eventual claim remains learned viewpoint recovery
from deployable actor observations, under a privileged geometric pointing executor.
