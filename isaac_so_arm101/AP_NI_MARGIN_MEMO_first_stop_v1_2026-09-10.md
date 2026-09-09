# AP NI margin memo — correct-stop@300

2026-09-10. **Status: 5 percentage points remains an unpinned operational candidate.**
No NI decision is made. These are existing-data, descriptive baseline measurements.

Under `first_stop_v1`, the fixed mixed pool gives:

| Driver | Correct stop by 300 | Rate |
|---|---:|---:|
| Circle | 149/384 | 38.80% |
| D4 memory | 178/384 | 46.35% |
| Oracle | 170/384 | 44.27% |

The relevant D4 baseline is 46.35% correct-stop, not its historical 68.75% ever-CLEAR
rate and not its rescored 62.50% true-CLEAR-before-termination rate. A new student can
change stop outcomes and the preceding trajectory, so these numbers are provisional
comparators until the final student and common evaluation wrapper are frozen.

An absolute 5 pp tolerance means accepting an expected loss of 5 usable stopped views
per 100 episodes, or 19.2 per 384. Relative to this observed D4 correct-stop rate,
that is about 10.8% fewer correct stops. A rate 5 pp below this point estimate is
41.35%. That is an illustration of the tolerance, **not a pass threshold based on
point estimates**; eventual NI requires the specified validated paired procedure.

On this endpoint, oracle minus D4 is -8/384 = -2.083 pp, with 27 oracle-only and
35 D4-only successes. The 5 pp candidate is 2.4 times the absolute observed gap.
This is neither evidence of equivalence nor a bound on available RL improvement.
The local probing oracle is not an optimal-policy certificate. An NI margin describes
an operational tolerance, not numerical equivalence or equal optimality.

The current results do not justify accepting 5 pp. A defensible justification needs
the downstream cost of a timeout/retry, the cost of handing over a false-positive
view, the minimum acceptable usable-view throughput, and the operational benefit
offered by the learned policy. False stops and timeouts have different consequences;
a single primary success rate should not silently make their tradeoff acceptable.
For example, any claimed deployability benefit must respect that the executor still
uses privileged geometry. Do not choose the margin to make an observed comparison pass.

Keep the candidate unresolved while the statistical and observation instruments are
repaired. Before learned-policy comparison, freeze the endpoint, operational margin
justification, final evaluation design/budget, and validated paired risk-difference
procedure. Baseline scores alone cannot supply the missing operational judgment.

## Requirements for the next task

- Use a validated paired risk-difference interval/test. Retain the defective historical
  conditional interval only as `legacy_conditional_ci`; zero discordance is not zero
  population uncertainty. Preserve historical counts and equality-test results as history.
- Distinguish independently trained networks, evaluation scene samples, and repeated
  renders. The three historical A/A pairings share the same scenes and some runs.
- Remove `1536*d` as a decision rule. Specify a justified power target or fixed maximum
  evaluation budget with the actual analysis procedure; any sequential rule needs its
  own validity justification.
- Resolve non-claim `vf_hat` and clipping semantics; rename `exec_over_cmd` to a name
  describing wall-projected/raw command ratio without changing its values. Add a
  separately defined measured-motion feature only in its own observation amendment.
- Establish online/offline observation equivalence and frame stacking before recurrence.

The claim remains: learned viewpoint recovery from deployable actor observations,
under a privileged geometric pointing executor. This memo does not authorize training.
