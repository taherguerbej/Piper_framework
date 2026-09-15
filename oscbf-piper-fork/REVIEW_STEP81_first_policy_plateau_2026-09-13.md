# First trained AP policy — independent check

Checked STEP80/81, launcher status and completion hashes, the training summary,
raw `episodes.csv`, saved health report, and `model_2000.pt` for `wd1_wt0_seed0`.
No training, fresh validation rollout or changes to the registered grid occurred.

**Verdict: training completed successfully, but its training-outcome curve plateaued.
This policy has not yet undergone the scheduled validation rollout.** The launcher
reports seed0 COMPLETE, seeds1/2 NOT_STARTED, configuration NOT_VALIDATED.

## Independently recomputed from episode records

| Window | Episodes | Correct stops | Correct-stop rate | False stops | Timeouts |
|---|---:|---:|---:|---:|---:|
| Whole run | 28,892 | 10,681 | 36.97% | 2,373 | 15,838 |
| First 100 iterations | 1,388 | 526 | 37.90% | 105 | 757 |
| Last 100 iterations | 1,445 | 526 | 36.40% | 125 | 794 |
| Last quarter | 7,222 | 2,648 | 36.67% | 588 | 3,986 |

These windows contain different training episodes; their descriptive differences
are not paired validation estimates. They support the plateau reading, not proof
that every parameter or behavior stayed unchanged.

The run completed 2,000 iterations and 48,000 vector steps (6,144,000 individual
transitions at N=128), in 14,476.74 learning seconds, approximately 4.02 hours.
The completion record includes initialization/check overhead and reports 4.03 h.
`model_2000.pt` records iteration 1999, consistent with zero-based iteration indexing.
All 13 floating state tensors are finite. All six actor weight/bias tensors differ
from `model_0.pt`: the actor did update. Completion hashes verify through the launcher.

The health record shows action standard deviations declining from approximately
0.993/0.992 to 0.240/0.0387. Combined with the flat outcome curve, this suggests
exploration narrowed without a demonstrated success improvement. It does not by
itself establish an entropy-setting bug or justify changing the current sweep.
The health checks report no implementation flags and no exhausted reset budget.

## Qualifications to STEP81's interpretation

- Low marginal correlation between bearing and heading does **not** prove that a
  nonlinear, frame-stacked policy never uses bearing. The reported confidence-conditioned
  headings are a descriptive pattern, not a causal feature ablation. Raw-angle
  correlations also require care because heading is circular.
- The evolving training success fraction cannot be directly ranked against circle's
  validation success fraction: scenes, policy sampling and populations differ.
- The policy has not failed a scheduled validation test: that stage is NOT_VALIDATED.
  Its evaluation on stored observation rows is an offline diagnostic, not a rollout.
- The 3.3 steps/s number is vector steps/s (about 424 individual transitions/s).
  The longer wall time increases the remaining compute estimate; no iteration or
  reward setting was changed in this review.

## Recommended next action

Retain this completed seed. Follow the registered per-session order with
`wd1_wt0_seed1` and then seed2 when the operator starts those sessions. Build the
still-owed validation readout before validating the configuration once. That paired,
deterministic evaluation on the same validation scenes can distinguish weak
performance from training-curve noise. Do not change rewards, entropy, observations
or seed selection based on this single run. No policy session was launched here.
