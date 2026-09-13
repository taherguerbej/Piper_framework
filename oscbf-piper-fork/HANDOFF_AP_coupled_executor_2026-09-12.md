> Update: the trial03 failures described below were corrected in v1.1. Read the [current handoff](HANDOFF_AP_coupled_executor_v1_1_2026-09-12.md) for 88 passing tests and the six passing replay fixtures. This document preserves the earlier findings.

# Handoff — AP coupled executor, nominal HOLD and handover

2026-09-12. Execution of [the authorized Step 1 prompt](PROMPT_NEXT_AP_coupled_executor_and_nominal_hold_2026-09-10.md).

**Status: implementation and bounded experiments delivered; the execution milestone
has not passed. Do not advance to teacher qualification or learning on this evidence.**
There are 86 passing CPU tests. Three physics fixtures complete; the three inter-arm
fixtures fail on a small but real violation of the modeled clearance. Actual Isaac
integration remains unverified because its environment has no accessible CUDA device
and lacks JAX/CBFpy.

## What was implemented

- [dual_config.py](oscbf/dual_arm/dual_config.py): finite positive arm weights in both
  objective terms, with legacy identity weighting and relaxation defaults preserved.
- [ap_coupled.py](oscbf/dual_arm/ap_coupled.py): one 12-DOF hard filter, yielding nominal
  HOLD, per-environment references, explicit source transitions, stale-input and
  infeasibility faults, shared training D2 arithmetic, final constraint checks and
  actuator-target acknowledgement. It is an experimental command-level executor;
  it does not yet close the measured plant safety gap found below.
- [ap_isaac_bridge.py](oscbf/dual_arm/ap_isaac_bridge.py): opt-in physics-step action-manager
  adapter replacing the legacy final writer, mandatory range rows, float32 target
  representation checks, per-environment reset, OSC command synchronization, and
  frozen v5-R nominal inference at 30 Hz. No legacy script enables it automatically.
- [ap_coupled_smoke.py](oscbf/dual_arm/ap_coupled_smoke.py): static fixture preparation,
  geometry/hash audit and bounded PyBullet position-actuator runs using the actual
  Isaac URDF. Full target, measured-motion and QP traces are saved.
- [execution contract](AP_EXECUTION_CONTRACT_v1.md) and
  [machine contract](oscbf/dual_arm/ap_execution_v1.json).
- Behavioral tests: [controller](oscbf/dual_arm/tests/test_ap_coupled.py) and
  [Isaac adapter doubles/frozen inference](oscbf/dual_arm/tests/test_ap_isaac_bridge.py).

Acquisition/recovery keep the right nominal source in HOLD. Both arms remain under
coupled safety authority. An accepted supervisor event switches left to HOLD and right
to v5-R without replacing the filter or reversing weights. Injected view loss pauses
nominal reaching and retains coupled authority. Acceptance/validity are test inputs,
not a new usable-view gate.

## Findings that determine the next step

**The action bridge is the remaining safety-contract problem.** The filtered velocity
is the rate of an accumulated position target. It is not the measured joint velocity.
In the constrained runs every issued QP/bridge velocity passes its inequalities, but
the position target reaches roughly 18 micrometres beyond the modeled margin and
measured motion crosses it by 1.6–1.7 micrometres. The simulator monitor terminates the
case. Available simulator inter-arm surface distances remain positive; that does not
turn the model-margin failure into a pass.

The next correction must account for accumulated target lead, sampled execution and
tracking uncertainty in the actual position-actuator path. Another check of the same
velocity inequalities is insufficient. Checking nonlinear target barriers before
writing would expose one failure earlier, but alone would still not certify the
trajectory of a lagging physical actuator. Do not merely lower the margin, raise the
violation tolerance, shorten the test, or change CLEAR.

**Timing also fails the intended real-time budget.** Constrained median filter times
are 41–51 ms on this CPU, versus a 16.67 ms physics tick. JIT startup is additional.
The offline simulator waits for Python, so its completion says nothing about meeting
a real-time deadline. A nominal speed cap also does not enforce a measured speed cap:
the handover fixture briefly reaches 0.150602 rad/s against a 0.15 rad/s command bound.

**Weight direction is verified, operational weight selection is not.** The analytic
coupled fixture verifies that 10:1 preserves more left nominal velocity and allocates
more correction to the right. In the physical comparison, range constraints dominate
most of the trajectory and inter-arm constraints become active only near the end.
Both ratios fail the same plant-margin check. Keep 1:1 as the default and 10:1 as an
experimental comparator; these results do not qualify either for operation.

**Geometry conventions needed correction.** Isaac's left base is +0.15 m in Y, the
right is −0.15 m, opposite the legacy deployment defaults. The new factory reads the
Isaac URDF. All arm joint origins/axes match; PyBullet/filter FK disagreement is below
4e-8 m and finite-difference barrier-gradient error below 2.3e-10. The collision proxy
has 17 spheres per arm, not the stale documented 12. Full camera/mount/mesh coverage
and carried-object coverage remain unresolved; the proxy places a camera on both arms
while the Isaac asset has one on the left.

## Results and reproduction

[Complete report, commands and limitations](artifacts/ap_coupled_v1_2026-09-12_trial03/REPORT.md).
[Machine summary](artifacts/ap_coupled_v1_2026-09-12_trial03/results/summary.json).
[Tracking diagnosis](artifacts/ap_coupled_v1_2026-09-12_trial03/results/tracking_diagnosis.json).
[Pre-simulation source/config hashes](artifacts/ap_coupled_v1_2026-09-12_trial03/manifest.json).
[Fixed fixtures](artifacts/ap_coupled_v1_2026-09-12_trial03/fixtures.json).
[CPU test log](artifacts/ap_coupled_v1_2026-09-12_trial03/cpu_tests.log).

| Fixture | Ticks | Outcome |
|---|---:|---|
| Free left motion, right nominal HOLD | 120 | Completes |
| Inter-arm, 1:1 | 101 | Modeled margin crossed; stopped |
| Inter-arm, 10:1 | 101 | Modeled margin crossed; stopped |
| Right limited, 10:1 | 101 | Modeled margin crossed; stopped |
| Left joint wall | 120 | Completes, no inter-arm activation |
| Frozen v5-R handover and view loss | 120 | Plumbing completes; reach success untested |

663 total physics ticks. N=4 is exercised only with articulation doubles for independent
state/reset/writer behavior. No actual vectorized Isaac run occurred.

Trial01 is preserved: all six hard-QP solves reported nonconvergence before physics
and commands were rejected. The installed explicit backend's internal numerical floor
causes this. Trial02 contains static preparation only; a tighter implicit tolerance
failed a CPU case and was not simulated. Trial03 uses the implicit backend, unchanged
hard constraints and margins, convergence plus independent KKT/primal checks, and an
exact feasible-minimizer check before iteration. There is no raw-command failure fallback.
The final trial03 source hashes were rechecked and match the current implementation.

The first task inspection recorded HEAD `d016a3bfdcedfb35cf584066b9699b5b41f14f33`;
verification on September 12 recorded `ebc642330feb1d9cd8e56b21153e2ff6821cdcd0` in this
shared workspace. This task made no commits or branch changes. Pre-existing dirty
files in the Isaac project and historical results were preserved. The execution code
changes are confined to this repository. `git diff --check` passes.

## How to proceed

Use [the next bounded execution prompt](PROMPT_NEXT_AP_position_actuator_contract_2026-09-12.md)
to close the actuator contract and timing gaps. Its first action is to reuse these
saved failures as regression evidence, not rerun an AP campaign.

After that gate passes on the actual command path, resume the roadmap: complete
observation/statistical contracts; qualify the dedicated privileged tangent teacher
as an experiment under this same executor; define and reacher-validate a usable-view
contract; then satisfy dataset/student prerequisites and consider bounded learning.
`first_stop_v1`, analytic CLEAR=0.90, historical `(p)` behavior and frozen baselines
remain unchanged. No teacher run, demonstrations, training, hardware or CAN commands
were performed. The 5 pp non-inferiority margin remains unpinned.
