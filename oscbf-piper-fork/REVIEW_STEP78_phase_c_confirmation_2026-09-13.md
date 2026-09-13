# Review of STEP78 — Phase C confirmation

The agreed design fixes are implemented. I checked the current mapper, environment,
training entry point, tests and saved confirmation outputs, and reran
`test_ap_rl_action.py`: ALL PASS. No main-repo source was modified and no training
or Isaac process was launched during this review.

## What is established

- Shared normalize-raw action mapper in training and policy evaluation.
- All-false PPO timeout flags, including the budget outcome C.
- Policy reseeding after environment construction and before runner construction.
- Explicit retry-exhaustion failure, finite-observation checks and disabled training
  wall traces. Training refuses an existing nonempty output directory by default.
- Saved N=8 smoke: 15 checks pass; 44 state arrays in six untouched environments
  remain exactly equal, with NaN-aware comparisons, after resetting two environments.
- Saved policy-path check: 25,370 driving rows, max direction difference 3.27e-6;
  observation equivalence and the legacy sweep no-op gate pass.
- E0 and the frozen observation, reward, stop and amplitude contracts remain intact.

## Small remaining confirmation gaps

1. **The seed test masks a broken helper.** In `test_ap_rl_action.py`, `build()` calls
   `seed_policy_init(training_seed)` and then calls `torch.manual_seed(training_seed)`
   again. I replaced the helper with a no-op in memory and reran the entire CPU
   script: it still exited 0 with ALL PASS, including seed isolation. The production
   helper is correct by inspection; the regression is ineffective. Remove the
   redundant seed call and require the test to fail with a no-op helper.

2. **The live budget test covers C, not a stop at 300.** The saved run has eight
   TIMEOUT outcomes, zero A/B outcomes, and pre-step hold counters only 0, 1 or 2.
   Its A/B assertions are therefore vacuous. The check for a pre-step run >= 10
   also does not test the relevant transition, which is run 9 plus a hot observation
   at decision 300. The separate pure episode test covers the rule, but not its
   complete live integration. Add controlled cases at k=299 for A, B and C and
   inspect exact terminal rewards, no-bootstrap flags and reset behavior. Expected
   rewards should use full-precision terminal visibility, not a `reward > 0.5`
   heuristic or rounded CSV values.

3. **Correct the handoff's A/A statement.** Policy 58/128 minus circle 52/128 is
   +4.6875 percentage points, outside the stated ±2.914 pp band. This still is not
   evidence of superiority: it is one diagnostic policy on one validation seed,
   and a paired interval is needed. Remove the incorrect “inside” explanation;
   preserve the “not a result” interpretation for the appropriate reasons.

4. **Qualify the equivalence interpretation.** The 102/128 exact first-episode
   matches and six bucket flips are reported honestly. The net count difference
   54−52 does not establish absence of a regression; opposing flips can cancel.
   Renderer churn is plausible and consistent with earlier evidence, but the two
   smoke runs use different scene seeds. Call this a measured train/eval discrepancy
   with the documented suspected mechanism, not a proven no-regression result.

These are targeted test/report corrections, not a request to redesign Phase C.
Close the seed-regression and terminal-boundary checks, correct the wording, then
proceed to the grid/validation launcher. The training grid remains unlaunched.
