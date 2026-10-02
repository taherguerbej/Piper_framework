# AP execution v1.1 — corrected position-command replay

2026-09-12. **88 CPU tests pass; all six unchanged physics fixtures complete.**
The previously failing inter-arm cases now retain positive measured and target
barriers for all 120 ticks. This closes the observed PyBullet regression; actual
Isaac integration and a physical tracking-invariance guarantee remain unverified.

## Changes

The QP now includes accumulated target lead. For G = −dh/dq and
e = previous_position_target − measured_q, add:

```text
G * u <= alpha(h(measured_q)) - G * e / dt
next_position_target = previous_position_target + dt * u
```

Equivalent lead correction is applied to range constraints. Before writing, check
the nonlinear target barriers and range at the represented actuator target. These
checks supplement the original velocity inequalities and shared D2 bridge; no
post-filter command clip, fixed-right mask, margin reduction or tolerance increase
was introduced. Measured-state/target guards fail explicitly. Endpoint checks do
not certify the intervening physical trajectory or bound actuator momentum.

The solver retains the original velocity box and removes only rows whose maximum
over that entire box is no greater than the bound. The complete original matrix
and KKT residuals remain checked and logged. Stable padded shapes and shared JIT
compilation reduce the numerical problems to 32 or 64 rows in constrained fixtures.
Solver, camera/range Jacobian and frozen-policy startup work is warmed before commands.
The compiled v5-R link6-origin FK is checked against the existing observation builder;
warmup does not consume estimator updates or modify policy history.

## Final replay

`fixtures.json` is byte-identical to trial03 (SHA-256
`f108ce85ee6ea61d711b9e72986de595fa717765ea6a57be03ffab8ed22daf24`).
Starts, commands, targets, range bands, 1:1/10:1 weights, margins and 120-tick limits
are unchanged. Every case is N=1. No stop-observation ticks were needed because no
fault occurred. Source/config hashes were recorded before physics in `manifest.json`.

| Fixture | Ticks | Minimum inter-arm barrier, µm | Median solve, ms | Median complete callback, ms | Callback p99, ms |
|---|---:|---:|---:|---:|---:|
| free | 120 | 200659.417 | 0.469 | 1.183 | 3.378 |
| inter_arm_equal | 120 | 21.515 | 0.917 | 1.737 | 9.422 |
| inter_arm_left10 | 120 | 21.516 | 0.871 | 1.632 | 3.885 |
| right_limited | 120 | 21.291 | 1.320 | 2.184 | 4.894 |
| joint_wall | 120 | 104271.829 | 0.950 | 1.753 | 4.385 |
| handover_and_view_loss | 120 | 200524.914 | 0.437 | 1.171 | 18.158 |

Barrier is sphere surface separation minus the unchanged 30 mm margin. The three
constrained cases retain about 21 µm of measured margin, with minimum target margins
about 17–18 µm. Both were negative in trial03. The joint-wall fixture's tightest
joint barrier remains positive, about 1.22e-8 rad; it has no inter-arm activation.
All commanded targets equal the recorded actuator API arguments, and all recorded
full-matrix velocity residuals remain within 1e-6. Raw NPZ files also retain measured
response, references, nominal and filtered commands, duals and constraint matrices.

Inter-arm constraints are active on 31 ticks in each constrained case when counting
the new `target_inter_arm` rows. The 10:1 ratio produces slightly more right correction
and less left correction than 1:1, but range requirements dominate this fixture.
This is not enough evidence to select an operational weight.

The same coupled authority remains active at all source transitions: acquisition/
right HOLD at tick 0, partial/right HOLD at 20, left HOLD/right frozen v5-R at accepted
handover 40, and both nominal HOLD/PAUSED on view invalidation at 80. The frozen source
uses an explicit diagnostic estimate, not a newly qualified perception or reach gate.

## Timing and remaining limits

Median constrained solves fell from trial03's approximately 41–51 ms to approximately
1 ms. Complete callbacks are measured separately, including source and target/range
checks. Timing tails still sometimes exceed 16.67 ms; `verification.json` records
every case's deadline exceedance count and maximum. These CPU/offline measurements
do not establish a hard real-time deadline. Do not treat solver warmup as a complete
watchdog or scheduling solution.

The handover fixture still peaks at 0.150602 rad/s measured velocity despite the
0.15 rad/s command bound. Maximum target-tracking error is 0.00619 rad. Thus the
command bound is not a certified measured-speed bound. Physical stopping from a
fault is not qualified by the passing replays: the new bounded stop-observation
path was not activated. A justified tracking bound and intersample trajectory
validation remain necessary for a stronger claim.

The available Isaac venv has no accessible CUDA device and lacks JAX/CBFpy, so actual
Isaac articulation/renderer validation remains blocked. The opt-in adapter is tested
with articulation doubles and frozen inference. Actual per-joint lead/effort limits,
float32 behavior near Piper barriers, camera/range integration, geometry coverage
and v5-R success from yielded postures still require the live integration gate.
No hardware, training, teacher qualification, dataset generation or CLEAR changes.

## History and reproduction

Trial03 failures remain intact. Trial04 first validated the lead-aware correction
on all six cases. Trial05 added precise constraint-group labels and policy/FK warmup;
all six passed but exposed camera-Jacobian compilation on the first tick. Trial06
moved that compilation into startup. These are bounded implementation regressions,
not a scene or baseline sweep.

From the repository root, run the test command in `cpu_verification.json`. For a
fresh physics replay:

```bash
env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_coupled_smoke \
  --prepare artifacts/ap_coupled_v1_1_reproduction

env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_coupled_smoke \
  --run artifacts/ap_coupled_v1_1_reproduction
```

Use a new directory. Inspect `results/summary.json`, not merely the process exit
code. The runner preserves failures and rejects changed source/fixture hashes.
