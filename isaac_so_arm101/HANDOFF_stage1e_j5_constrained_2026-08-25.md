# STAGE 1e — constrained-j5 diagnostic: **the slamming is gratuitous**

Seed 0, Stage 1 baseline, `|a_j5| <= 0.7` enforced in the action term. 1500 iterations.
Config diff verified: the only differences from the Stage 1d probe baseline are
`class_type`, `clipped_joint_name`, `clipped_joint_limit`.

Run with the three amendments agreed before starting: full acceptance table rather than
four numbers, the "-72 ceiling" test dropped as confounded with training age, and signed
`a_j5` logged for the first time.

## PRE-REGISTERED READING 1 APPLIES

> *constrained reward reaches within ~10% of Stage 1's converged reward -> the slamming
> was gratuitous; a per-joint posture term is a reasonable next lever*

Converged training: **166.45 vs baseline 162.75 (+2.3%)**, EE error 0.0570 both,
success 0.6705 vs 0.6689. The constrained policy does not merely come within 10% — it
**edges the baseline**.

It is slower to get there (iteration 300: 94.9 vs 156.8), so the gentle solution is
harder to FIND, not less capable. Stage 1d's "leaving the basin paid" was true at that
moment; it was a faster path, not a better destination.

## Full table (seed 0, 512 held-out targets)

| # | metric | baseline | 1e clip | Δ | bar | base | 1e |
|---|---|---|---|---|---|---|---|
| 1 | settled EE err (static_left) | 1.9112 cm | **1.7733** | −7.2% | <= 2.0 | PASS | **PASS** |
| 2 | success_at_3cm (static_left) | 0.9597 | 0.9621 | +0.2% | >= 0.85 | PASS | **PASS** |
| **3** | **ratio vs static-left — GUARD** | 0.9972 | **1.0015** | +0.4% | **>= 0.95** | PASS | **PASS** |
| 4 | RMS \|a\| worst joint | 0.9981 | **0.7000** | −29.9% | <= 0.7 | FAIL | **PASS** |
| 5 | mean \|a_j6\| | 0.2819 | 0.2780 | −1.4% | <= 0.1 | FAIL | FAIL |
| 8 | settled p95 cmd rate | 5.5301 | 6.1156 | **+10.6%** | <= 0.15 | FAIL | FAIL |
| 9 | sign reversal rate | 0.5296 | 0.5224 | −1.4% | <= 0.05 | FAIL | FAIL |
| 10 | min inter-arm (after 1 s) | 0.0565 | 0.0513 | −9.1% | >= 0.05 | PASS | PASS |
| s11 | settled p95 \|q_des−q\| | 0.3363 | 0.3111 | −7.5% | <= 0.10 | FAIL | FAIL |

**The guard held** (1.0015). Constraining j5 does not damage the decoupling result.

## The finding that matters more than the reading

**The policy still wants j5 pinned. It saturates whatever bound exists.**

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| baseline, applied | 0.108 | 0.172 | 0.429 | 0.369 | **0.998** | 0.338 |
| 1e, **received** (policy output) | 0.108 | 0.172 | 0.429 | 0.190 | **1.000** | 0.333 |
| 1e, **applied** (post-clip) | 0.108 | 0.172 | 0.429 | 0.190 | **0.700** | 0.333 |

The 1e policy emits `a_j5 = -1.0` and is clipped to `-0.7`; applied RMS is **0.700**, i.e.
it sits on the new bound essentially always (signed mean **-0.6999**). Metric 4 passes
**by construction, not by choice** — the policy did not discover the interior, it was
prevented from leaving it and pressed against the fence instead.

Combined with identical task performance at 0.7 and at 1.0, the conclusion is:
**j5's position is very nearly irrelevant to the task reward.** It is a near-null DOF,
like j6, and both drift to whatever bound exists because nothing prices posture per joint.
**Metrics 4 and 5 are one problem, not two.**

**SIGNED `a_j5`, measured for the first time.** Baseline mean **-0.9971**, 99.04% of
samples at exactly -1.0. D1's 2048 IK solutions all lie in `[-0.563, -0.126]` — so the
policy saturates in the **same direction the kinematics want**, roughly 2x past the
largest value any solution needs. It is overshooting a sensible direction, not choosing
the wrong side. That closes the question raised before this run started.

## What this rules in and out for the next lever

* **A per-joint posture term is now justified** by reading 1 — and the same evidence
  predicts it must have per-joint IDENTITY, not `Σa²`. Stage 1b already showed a
  magnitude penalty redistributes effort (j4 -> j6) rather than reducing it, and 1e shows
  the policy presses any bound it is given. A term that says "j5 near its IK range"
  would work; a stronger `action_l2` will not.
* **Metrics 8, 9 and spec-11 are NOT the j5 problem.** Removing j5 saturation entirely
  left metric 9 at 0.522 (was 0.530) and made metric 8 *worse* (6.12 vs 5.53). Command
  chatter survives every lever tried across 1b, 1c and 1e. It is a separate, still
  unexplained mechanism and it now owns three of the remaining failures.
* **Metric 4's bar is achievable and is not the thing that is wrong.** The interior basin
  does the task at full performance. That question is settled.

## Entropy sanity check

1e: 0.96 -> 0.36 by iteration 30, oscillating 0.28-0.33, dipping to 0.12 near 300, back to
0.39 at 1499. The baseline ends at 0.36 on the same 1500-iteration horizon. Same family,
converged normally, comparison valid. (The "collapse to 0.10 and stay" reported in Stage
1d was a 300-iteration window; over the full run adaptive-KL raises it again in both.)

## TWO EVALUATION-HARNESS DEFECTS FOUND HERE, both fixed

Both would have produced a WRONG published conclusion, and both were caught because the
numbers were impossible rather than merely surprising.

1. **`eval_v5r.py` hardcoded `DualPiperV5REnvCfg` and the baseline task id.** The 1e
   checkpoint was therefore first evaluated in the UNCONSTRAINED env — a policy measured
   in an env it was never trained in, reporting j5 back at 1.000. Now resolved from
   `--task` via the gym registry. **Stages 1b and 1c are unaffected**: they varied only
   reward weights, and rewards play no part in evaluation.
2. **Metrics 4/5 read `action_manager.action`**, which is the action as RECEIVED
   (post-wrapper-clip, pre-term-processing), not as APPLIED. Identical for the baseline,
   divergent for any variant that narrows the action space. Now recorded separately —
   and the divergence is itself reported above, because "what the policy wants" versus
   "what the plant got" is the core evidence in this hand-back.

Suite green: **278 passed.**
