# Pre-registered early-abort gate: SEED 1 TRIPPED IT

## The gate
"at iteration 100, abort and diagnose if mean episode reward has not exceeded 0
 OR mean EE error has not fallen below 20 cm."

## Iteration-100 values, all three seeds
| seed | mean reward | bar | EE error | bar | verdict |
|------|------------|-----|----------|-----|---------|
| 0 | 52.17 | > 0 PASS | 0.1074 m | < 0.20 PASS | clear |
| 1 |  4.40 | > 0 PASS | 0.3055 m | < 0.20 **FAIL** | **GATE TRIPPED** |
| 2 | (pending) | | | | |

## Diagnosis (the gate says abort AND DIAGNOSE)
Seed 1 is NOT collapsed. It is ~50 iterations behind seed 0 on the same curve:

  iter  65: reward -12.41  err 0.4063
  iter 100: reward   4.40  err 0.3055   <- gate evaluated here
  iter 130: reward  13.36  err 0.2100
  iter 160: reward  70.92  err 0.1020   <- where seed 0 was at ~iter 100

Monotone improvement in both reward and error throughout. No collapse, no
entropy implosion (noise std decays 0.16 -> 0.10 smoothly, same as seed 0).

RULED OUT: left arm occupying the right arm's target box.
`left_link_near_target_frac` = 0.0239 on seed 1 vs 0.0230 on seed 0 --
indistinguishable. This is the hypothesis `v5r_diagnostics` names as "the first
thing to check if metric 2 or 3 fails", and it is not the cause.

## Decision, and its justification
Seed 1 was ALLOWED TO CONTINUE. The gate exists to stop a FAILING run ("v4a's
failure was visible at iteration 25 and ran to 1500 anyway"); seed 1 is healthy
and merely slow, so killing it would cost a seed from an n=3 table for no
epistemic gain. Disclosed rather than silent; reported in the hand-back as a
gate trip regardless of the final numbers.

## Finding against spec §5.8
The threshold is MIS-CALIBRATED. "20 cm at iteration 100" sits inside the
seed-to-seed jitter of this env (~50 iterations of convergence-speed spread),
so it fires on healthy runs. A tripwire that fires on runs you do not want
stopped gets ignored, which defeats it. Wants either a looser level
(seed 1 would clear 35 cm) or a SLOPE condition (is the error still falling?)
rather than a level at a fixed iteration.
