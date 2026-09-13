# Review — AP-3.2 brief (the stop fix), with two measurements that change it

Reviewed 2026-09-07 on `dev/hw-mainset`, against STEP53 and STEP55 logs. Both measurements below are
offline, counterfactual on the `true_vf` rows (`aggregate_ap3_b`'s definition, so directly comparable to
0.181), and cost no GPU. **The brief's central bars are unreachable as designed, and a one-line change
the brief does not contain reaches them.**

## The three recorded decisions — agree with all three

Item 5 out (the early window is the one that matters); a3 masked on EXECUTABILITY with pulsed-a3 as the
named path back; (q) 2-D. No change.

## Measurement 1 — the PRIOR-population false stops are not the denominator's

Split by "trusted claim at take-over" (`latched[0] | claim[0]`), applied identically to both arms:

| arm | trusted at take-over | NOT trusted at take-over |
|---|---|---|
| LIVE (STEP53 true_vf rows) | 2/40 = **0.050** | 11/32 = **0.344** |
| 1/r² tracked (STEP55 tracked_ref rows) | 1/39 = 0.026 | 11/33 = 0.333 |

**Same 11 envs, same rate, under both denominators.** STEP55 §3 read the PRIOR entries' 0.333 as the
tracker's fallback failing; it is the *population* failing, and LIVE fails it identically. So half (a) of
the brief — arm from trusted only, LIVE otherwise — makes arm 2 equal to LIVE on exactly the envs that
carry 11 of 13 false stops. Arm 2's predicted overall rate is ≈ 0.54 × 0.03 + 0.46 × 0.34 ≈ **0.17**.
The bars "< 0.05 overall" and "PRIOR < 0.10" cannot be met by (a) + (b), and the "do not tune, do not try a
third law" clause would then record a failure of a fix that never touched the cause.

## Measurement 2 — the cause is the stop's gate, and gating it works on the existing logs

Those envs have no trusted claim because `c_hat` is low. The stop run counts every **LIVE** frame
(`ap1_osc.py`: `vfh_run` gated on `isfinite(vf_hat)`, i.e. c_hat ≥ 0.10) — not every **CLAIM** frame
(c_hat ≥ 0.90 ∧ border ∧ FK-clear). (p) already says "gate = the claim"; the stop itself is not claim-gated.
Counterfactual on the same LIVE true_vf rows, the stop run counted on CLAIM frames only:

| stop run counted on | false stops | trusted | not trusted | fired | recall after true exit (delay) |
|---|---|---|---|---|---|
| LIVE frames (today) | 13/72 = **0.181** | 0.050 | 0.344 | 20/72 | 0.976 (13) |
| **CLAIM frames** | 4/72 = **0.056** | 0.050 | **0.062** | 12/72 | 0.929 (12) |

**One line of executor code, no new denominator, no new law: false stops 0.181 → 0.056, the not-trusted
population 0.344 → 0.062.** Cost: recall after a true exit 0.976 → 0.929, and 8 fewer firings — some were
true stops. That recall cost must be a reported column with its own bar.

## What (b) is still for

(b) — `vf_perenv` recomputed at the FK re-projection of the frozen point — targets a different defect:
the CLEAR under-read (1/r² arm: 0.941 median, 65.8 % ≥ 0.90 vs LIVE 1.007 / 98 %) and the latch precision.
It is not the false-stop fix. Keep it as an arm; do not expect it to move false stops.

## Recommended AP-3.2

**Arms** (one axis between neighbours; 3 seeds; both rows; joint hold + hysteresis; REST; A = 0.30):
1. LIVE denominator, stop on LIVE frames — the incumbent. (vf_hat row exists: STEP55 §4.1 `jointhold_seed*`;
   only the 3 `true_vf` cells are new.)
2. LIVE denominator, **stop on CLAIM frames** — the gate, alone.
3. (b) law + stop on CLAIM frames — the gate plus the fuller denominator.
Drop (a): under the gate the not-trusted population is handled at the stop, and a tracker armed from the
PRIOR is never consulted for a stop on a non-claim frame anyway. 15 GPU cells, ~50 min.

**Pre-registered bars for arm 2** (the gate), written against the counterfactual prediction so a miss means
something: false stops < 0.05 overall — **counterfactual predicts 0.056, and the A/A band on 72 is ±0.028, so
the bar sits inside the noise of the prediction; record that before the run and do not move the bar after**;
not-trusted rate < 0.10 (predicted 0.062); **recall after true exit ≥ 0.90** (predicted 0.929); latch p90 ≤ 5 mm;
0 > 20 mm; stops-at-truly-CLEAR ≥ 0.75 — this one is the real unknown: fewer false firings should lift it
from 0.652 (§4.1), but the 8 lost firings pull the other way.

**Arm 3 adds**: CLEAR-bin vf_hat median within one quantum of 1.000 (the 1/r² arm's 0.941 is the failure
mode); corr(n_fp, n_red) on ≥ 2 % excursions near LIVE's 0.74–0.77 (§6.1's diagnostic).

**(p)** re-pins to the best passing arm; **item 6's deployable row re-runs on a PASS** as the brief says.
If arm 2 passes and arm 3 does not add, the fix is one line and (b) is shelved with its numbers.

## Two smaller points

- The counterfactual was measured on task-hold cells; the false-stop count is on DRIVING frames, which the
  hold does not touch, so it transfers to the joint-hold rollout.
- Arm 1's `vf_hat` row already exists with the joint hold (STEP55 §4.1). Reuse it; the brief's "3 arms × 3
  seeds" implies re-running it, which is 3 cells of GPU for nothing.

**If only one thing changes: replace half (a) with the claim gate.** Without it, AP-3.2 is pre-registered to
fail on a population its fix does not reach; with it, the existing logs already predict a pass to within
the A/A band.
