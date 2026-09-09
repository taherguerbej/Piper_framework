# AP episode amendment — first_stop_v1

2026-09-10. Authorized by execution of `PROMPT_NEXT_AP_episode_contract_rescore_2026-09-10.md`.
The companion JSON is the scorer's versioned contract. Its SHA-256 is recorded in
`AP_EPISODE_CONTRACT_first_stop_v1.freeze.json` before any new endpoint is computed.
This is an amendment informed by an existing-data audit, not a pre-registration on unseen data.
Historical documents and results retain their original meaning under `legacy_reentry`.

The episode starts immediately before the first direct RECOVER action. State s_0 is the
accepted start, s_k is after k control transitions. At each state the existing (p) decision
takes precedence over timeout. At the first stop, aligned analytic true vf >= 0.90 is
A / CORRECT_STOP; below 0.90 is B / FALSE_STOP. If there is no stop through s_300,
the episode is C / TIMEOUT. There is no 301st transition and no re-entry within the episode.
Reaching true CLEAR alone does not terminate. CLEAR at the start or at termination counts.

Primary: correct-stop@300. Secondary: true-CLEAR@300, correct-stop@150,
true-CLEAR@150, false-stop@300 and timeout@300. The @150 metrics query this same episode
through min(150, termination_step). Earlier CLEAR followed by a false stop is B; CLEAR
without a stop is C. Neither is primary success. No later record can change these fields.

## Source timing, verified before scoring

At reviewed HEAD `d016a3bfdcedfb35cf584066b9699b5b41f14f33`, `scripts/rsl_rl/ap1_osc.py`:

- Lines 974–996 save accepted START truth separately; direct `ctrl_start` is zero.
- Lines 1028–1056 read the previous rendered truth and evaluate the stop before physics.
- Line 1107 records `exited[k]` before `env.step` at 1111.
- Line 1132 records post-action truth in `vf[k]`, corresponding to s_(k+1).
- Consequently s_0 uses `start_state.npz['vf']`; s_k uses `ap2.npz['vf'][k-1]` for k>=1.
  A stop at decision row 300 uses truth row 299. It is eligible, although the historical
  loop then executes a hold transition that this episode excludes.
- The harness records 360 decisions and 360 post-action truths. The last truth s_360 has
  no corresponding recorded decision. The legacy `true_exit_step` observes through s_359.

The frozen (p) predicate is finite vf_hat in [0.90, 1.036], AND last_claim, for 10
consecutive decisions. Do not replace it with true vf, the separate three-claim diagnostic,
or a freshly reconstructed counter. `exit_step` is the final assignment and is not an
immutable first event. Use the chronological `exited` trace.

Same-iteration stop/re-entry cannot hide the first stop under this source and configuration:
stopping requires vf_hat>=0.90; re-entry requires the same vf_hat<0.80 for 10 steps.
`v5s_student_adapter.py:664–684` resets claim/latch state but does not change `last_vf_hat`
or `last_claim`. No adapter call occurs between the two checks. In addition, the re-entry
counter is zero on the first stopping step. Audit the stored hold amplitude and last-stop
assignment against the trace; preserve any inconsistency as an integrity failure.

## Serialization and integrity

Immutable fields: first_stop_step, first_stop_true_vf, first_true_clear_step,
first_correct_stop_step, termination_step, termination_reason,
true_clear_before_or_at_termination and the four horizon flags. Event times are elapsed
steps. JSON uses null and CSV uses an empty field for absent events; unknown outcomes have
status `unresolved`, not A/B/C. No NPZ sentinel is needed: outputs use JSON and CSV.
Required non-finite truth, malformed input, or missing boundary evidence is an integrity
failure, never an automatic failed episode. An already observed early stop does not require
later observations to reconstruct its episode. Retain all 384 planned cases per driver
in accounting, including difficult or low-range scenes.

## Provenance and claim limits

The nine fixed mixed-pool cells contain 384 scene cases per driver, paired by seed and env ID
after validating saved starts and target information. Driver runs are not extra independent
scenes. Full placed leaf geometry is absent; matching saved diagnostics cannot certify its
bit-identical identity. No old scenes are regenerated in this task.

This computes each recorded driver's prefix under a terminal boundary. It does not verify
a future live reset wrapper, final-student baselines, or policy learning. The eventual scope
is learned viewpoint recovery from deployable actor observations, under a privileged
geometric pointing executor. The 5 pp NI margin remains an unpinned operational candidate.
