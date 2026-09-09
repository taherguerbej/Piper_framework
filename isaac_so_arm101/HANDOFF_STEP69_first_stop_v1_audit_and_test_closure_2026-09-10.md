# STEP69 — independent audit of first_stop_v1, and the test gaps it exposed

2026-09-10. Reviewed source HEAD: `d016a3bfdcedfb35cf584066b9699b5b41f14f33`.

Continues `PROMPT_NEXT_AP_episode_contract_rescore_2026-09-10.md`, whose deliverables were built in
STEP68. This task audited that work rather than redoing it, then closed what the audit found.
CPU only. No Isaac, renderer, CUDA, hardware, dataset generation, student training or PPO was
launched. The frozen contract was not edited. Nothing was committed.

## 1. Verdict

**STEP68's results stand. No delivered number is wrong.**

I reimplemented the scorer from the contract prose, without importing STEP68's module, and
recomputed the whole report from the raw arrays. Every figure reproduces exactly: the primary
endpoint, all nine per-seed cells, the timing percentiles, both paired tables, the trace audit,
and the legacy comparison. A six-dimension adversarial audit filed 22 findings; 16 were refuted
on verification and 6 confirmed, **all minor, none blocking, none affecting a reported result**.

What the audit did find is that the test suite was weaker than the code. **Eight of fifteen
seeded defects survived the delivered 16-test suite.** They are now all caught.

| Driver | Correct stop @300 (primary) | True CLEAR @300 | Correct stop @150 | B false stop | C timeout |
|---|---:|---:|---:|---:|---:|
| Circle | 149/384 (38.80%) | 210/384 | 114/384 | 36 | 199 |
| D4 memory | **178/384 (46.35%)** | 240/384 | 119/384 | 52 | 154 |
| Oracle | 170/384 (44.27%) | 233/384 | 115/384 | 50 | 164 |

## 2. What was independently reproduced

Recomputed from `p3_results/stage0b/k1_mixed/*/ap2.npz` with a scorer written from the contract
text, not from `ap_episode_first_stop_v1.py`:

* A/B/C per driver, per scene seed and pooled — every cell of REPORT.md's first table.
* Per-seed primary counts: circle 43/56/50, D4 53/66/59, oracle 57/55/58.
* Timing: first CLEAR n/median/p90, correct stop, and CLEAR-to-correct-stop delay, all three drivers.
* Paired 2x2s: D4 versus circle 133/45/16/190 (+7.552 pp); oracle versus D4 143/27/35/179 (−2.083 pp).
* Trace audit: re-entry 11/22/19 scenes, final-stop overwrite 4/16/13, stops after 300 at 14/24/13,
  CLEAR first reached after termination 17/24/27.
* Diagnostics: D4's 62 CLEAR-positive failures split 55 timeout / 7 later false stop; 45 of its 52
  false stops never reached CLEAR; 99 of its 154 timeouts never reached CLEAR.
* The two singular identifications: no first stop at exactly 300, and the one episode first reaching
  CLEAR at exactly 300 is circle seed 12346 env 81 — confirmed by exhaustive search.
* Legacy counts through the **unchanged** `aggregate_stage0_k1.buckets`: 159/39/186/0, 191/59/134/0,
  176/55/153/0, and CLEAR@150/@300 of 180/227, 197/264, 207/260.
* `ap2.npz['start_vf']` is array-identical to `start_state.npz['vf']`, so s_0 truth is unambiguous.
* The contract's source claims: `exited` is appended at `ap1_osc.py:1107` before the environment
  step; `LOG["vf"]` at 1132; the (p) parameters recorded in every cell are `vf_hat` / `claim` /
  0.90 / 1.036 / hold 10; `v5s_student_adapter.reset` clears `_claim_run` but does not touch
  `last_vf_hat` or `last_claim`, which is what makes a same-iteration stop-then-re-entry impossible.
* The frozen contract SHA-256 `7bb926…caa2d` matches the file on disk.

## 3. The audit

Six dimensions, each verified by adversarial refutation of every finding it filed.

| Dimension | Filed | Confirmed |
|---|---:|---:|
| Scorer semantics versus the contract | 3 | 0 |
| Prompt requirement coverage | 3 | 0 |
| Test adequacy and mutation testing | 7 | 3 |
| Report and handoff claim truth | 2 | 1 |
| Reproduction and integrity guarantees | 2 | 0 |
| Contract documents and provenance | 5 | 2 |

The confirmed six, after de-duplication: three test-coverage gaps, one conformance defect in
`episode_row`, and one off-by-one line citation found twice. All are addressed in section 4.

Notable refutations, recorded so they are not re-filed: the missing NPZ sentinel is a documented
scope decision, not an omission; float32 truth values equal to 0.90 exist in the cells but none sits
at a stop row; the 673/6 predicate-window audit is stated over the full historical record and is
accurate as written; all twelve saved start fields plus `target_root` really are array-identical
across drivers under NaN-aware comparison.

## 4. What changed here

**One code fix.** `rescore_ap_first_stop_v1.py:154` validated finiteness over the entire truth
column, 361 entries, when the legacy audit reads only the first 360. A non-finite value at s_360 —
beyond every episode's budget, consumed by nothing — would have turned a fully reconstructable
episode into `unresolved`. That contradicts first_stop_v1's post-terminal invariance. The check now
covers exactly the states that are read. **Output-neutral and proven so**: every `vf` entry in all
1,152 episodes is finite, and all five scored artifacts re-generate byte-identical.

**Five tests added, 16 to 21.** Each was written against a defect that previously survived:

* `true_clear_before_or_at_termination` was asserted by nothing. Replacing it with a constant left
  both the suite and the full pipeline green.
* `trace_events` had no test at all, though it is the sole source of the required trace-audit table.
  Swapping its two return values was silent.
* `legacy_episode`'s STALL branch had zero coverage and bucket D was never produced by any test. The
  single legacy fixture missed it twice over: it passes `exit_step >= 0`, so the D/C expression is
  never evaluated, and its `v_cmd` of 0.014 is below the 0.020 trigger anyway.
* The legacy A/B split at exactly 0.90 was untested.
* The `episode_row` conformance property above.

**One errata file.** `AP_EPISODE_CONTRACT_first_stop_v1.md:27` cites `env.step` at `ap1_osc.py:1111`;
it is on 1110. The numeral only — the claim the sentence makes is correct.

**It cannot be patched in place, and this is worth knowing.** The freeze record pins the SHA-256 of
the contract **prose as well as the JSON**, and `load_contract()` re-checks both on every run. I
confirmed by experiment that appending one character to the `.md` raises
`IntegrityError: Frozen contract changed` and the entire pipeline refuses to run. Correcting the text
would cost the "hash recorded before the endpoint was scored" property. The defect is therefore
recorded in `AP_EPISODE_CONTRACT_first_stop_v1.ERRATA.md` and should be fixed at the next legitimate
re-freeze, which is the live-wrapper contract revision. **Do not re-freeze first_stop_v1 to correct it.**

## 5. Mutation evidence

Fifteen seeded defects, each applied singly to a scratch copy, suite re-run:

| Suite | Mutants surviving |
|---|---:|
| STEP68, 16 tests | **8 of 15** |
| STEP69, 21 tests | **0 of 15** |

Survivors under the old suite: the constant `true_clear_before_or_at_termination`; swapped
`trace_events`; four STALL variants (run length off by one, bucket D deleted, the `amp > 0` conjunct
dropped, the counter never reset); the `episode_row` over-require; and the legacy A/B boundary
flipped to strict. The seven the old suite already caught — misaligned stop truth, `exited[:budget]`
excluding the s_300 decision, `>` for `>=` on CLEAR, last-stop-not-first, `<= h+1` horizons, the
dropped start row, and missing evidence returning TIMEOUT — still die.

Two mutants I first recorded as survivors were my own harness errors: one `sed` used the wrong
indentation and never applied, and a `min(terminal+1, len-1)` rewrite is a no-op because
`len(states) == terminal+1`. Both die once seeded correctly. Recorded because the first run of the
battery printed them as passes.

## 6. The result directory was regenerated, not rewritten

`p3_results/stage0c/first_stop_v1/` now records a run made with the corrected code, so its manifest
hashes match the files that exist. Before replacing it I diffed the old and new scored artifacts:
`REPORT.md`, `per_env.csv`, `per_env.json`, `summary.json` and `paired_descriptive.json` are
**byte-identical**. Only timing, output path, interpreter versions and the two source hashes for the
files I edited differ. The superseded STEP68 manifest, validation and delivery records are preserved
verbatim under `p3_results/stage0c/first_stop_v1/superseded_step68/`.

All nine validation checks PASS, including the unchanged-aggregator cross-check on all nine cells and
input immutability over 65 hashed files with zero changed paths.

## 7. Retraction and sharpening of my own STEP67 claim

STEP67 section 3(a) reported that a first-stop-terminal contract moves D4 from 264 to 240 of 384 and
called that the cost of the contract choice. The arithmetic is right and reproduces, but the framing
invited a misreading. **240/384 = 62.5% is a true-CLEAR diagnostic, not an operating point.** The
rate that describes what RECOVER actually delivers is correct-stop@300 = **178/384 = 46.35%**. The
gap between them, 62 episodes, is the population that reaches a good view and fails to hand it over.
Any margin, reward or comparison must be anchored to 46.35%, not to 62.5% and not to the historical
68.75%.

## 8. Limits, unchanged

* Offline rescoring of recorded trajectories. It does not validate a live terminal or reset wrapper,
  and does not test asynchronous vector resets.
* Placed leaf geometry is not archived, so scene identity across drivers is supported by saved starts
  and `target_root`, not certified.
* The executor still points using privileged target geometry. Removing privileged actor inputs does
  not make the loop deployable.
* Baselines are provisional until the final student is frozen; `(p)`'s false-stop rate is
  student-dependent, so D4's rate moves with the student even though its steering does not.
* 5 pp remains unpinned. Nothing here justifies accepting it.

## 9. Reproduce

From the project root, CPU Python with NumPy:

```bash
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/rsl_rl -p test_ap_episode_first_stop_v1.py -v
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 scripts/rsl_rl/rescore_ap_first_stop_v1.py --project-root . --out /tmp/ap_first_stop_v1_check
```

21 tests, OK. The CLI refuses an existing output directory, so use a fresh path. Expect
`REPORT.md`, `per_env.csv`, `per_env.json`, `summary.json` and `paired_descriptive.json` to be
byte-identical to the committed record; `manifest.json` and `validation.json` differ in timing and
output path by construction.

## 10. Next task, unchanged from STEP68

Statistical-tool and observation-contract repair: a validated paired risk-difference procedure with
the old interval retained only as `legacy_conditional_ci`; A/A dependence handled honestly;
training seeds, evaluation scene seeds and repeated renders separated; `1536*d` removed as a decision
rule; non-claim `vf_hat` and clipping semantics versioned; `exec_over_cmd` renamed to describe the
wall-projected-over-raw command ratio it actually computes; online/offline observation equivalence
established; frame stacking specified before recurrence. No optimization, no training.

Then the environment build, then both dataset gates, then the main set and the final student, then a
separately specified PPO experiment. Steps 2 through 6 were not executed here.
