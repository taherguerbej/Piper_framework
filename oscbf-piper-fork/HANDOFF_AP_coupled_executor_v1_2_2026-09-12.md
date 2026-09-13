# Handoff — AP fresh-state fault handling and follow-up experiments

2026-09-12. **91 CPU tests pass. Fresh-state stop handling is corrected, including
vector-environment failures. Two injected-fault physics rehearsals retain modeled
and range safety throughout 20 stop-observation ticks.**

The previous [v1.1 handoff](HANDOFF_AP_coupled_executor_v1_1_2026-09-12.md) records
the six passing normal fixtures and the repaired accumulated-target safety regression.
This continuation changes fault handling and adds bounded diagnostic CLI options;
it does not change nominal controller equations, weights, margins or AP thresholds.

## Code changes

- [Controller/bridge](oscbf/dual_arm/ap_coupled.py): a stale, future or invalid input
  cannot supply a stop target. An optional independent backend reader returns a
  joint vector and timestamp; both are validated before use. If no fresh state is
  available, latch the fault, issue no stale/invented target and report the need for
  an independent backend watchdog. A stop failure no longer hides the original fault.
- [Isaac adapter](oscbf/dual_arm/ap_isaac_bridge.py): supplies a fresh articulation
  reader and attempts stopping every environment when a batch fails. A bad sample
  in one environment cannot prevent attempts to stop the others. Any incomplete
  stop is an explicit fault, never silently reported as success.
- [Smoke runner](oscbf/dual_arm/ap_coupled_smoke.py): adds `--only`, `--cpu-threads`
  and `--fault-tick`. Selection uses already registered fixtures. Thread settings
  affect only the standalone worker; omission preserves the inherited setting.
  Fault injection exercises the existing stale-state path, and stop observations
  now include range and collision checks.
- [CPU controller tests](oscbf/dual_arm/tests/test_ap_coupled.py) compare genuinely
  different expired and fresh poses, reject an expired backend sample, and preserve
  all existing regressions. [Adapter tests](oscbf/dual_arm/tests/test_ap_isaac_bridge.py)
  verify that an unreadable environment does not prevent stopping the other three.
- [Contract](AP_EXECUTION_CONTRACT_v1.md) and
  [machine contract](oscbf/dual_arm/ap_execution_v1.json) now include v1.2 fresh-state rules.

## Fault-stop evidence

[Registered protocol](AP_FAULT_STOP_EXPERIMENT_2026-09-12.md).
[Machine comparison](artifacts/ap_fault_stop_comparison_2026-09-12.json).
[Reaching stop trace](artifacts/ap_stop_reach_2026-09-12_v2/results/handover_and_view_loss_fault.json).
[Inter-arm stop trace](artifacts/ap_stop_interarm_2026-09-12_v2/results/right_limited_fault.json).

| Fixture | Injected stale-state tick | Stop observation | Final maximum joint speed | Maximum joint displacement after stop target |
|---|---:|---:|---:|---:|
| Frozen reaching | 60 | 20 ticks / 333 ms | 1.688e-5 rad/s | 0.0003301 rad |
| Right-limited inter-arm case | 90 | 20 ticks / 333 ms | 8.585e-6 rad/s | 0.00005322 rad |

Both faults latch as expected. All observed model barriers remain nonnegative,
range stays within the unchanged band and available simulator inter-arm distances
remain positive. The pre-fault measured trajectories match their earlier runs
exactly. Fault entries remain faults in the result schema; these are not successful
reaching episodes. The tests cover these two states and this configured PyBullet
plant, not arbitrary momentum, actuator behavior or complete measurement loss.

Fresh-state regression evidence and source/config hashes are in each `_v2` directory:
[CPU verification](artifacts/ap_stop_reach_2026-09-12_v2/cpu_verification.json) and
[latest manifest](artifacts/ap_stop_reach_2026-09-12_v2/manifest.json).
The earlier stop traces are retained to preserve the audit history.

## Timing experiment: hypothesis not established

[Protocol](AP_CPU_THREAD_EXPERIMENT_2026-09-12.md) and
[comparison](artifacts/ap_cpu_threads_comparison_2026-09-12.json).

The handover fixture was replayed with exactly 20 versus 1 PyTorch intra-op threads
in separate workers. Both completed 120 ticks without a deadline overrun. Maximum
complete-callback time was 3.54 ms with 20 threads and 4.15 ms with one; commanded
and measured trajectories were identical. This bounded comparison did not reproduce
trial06's timing spikes or establish thread count as their cause. **The default
thread setting remains unchanged.** Historical overruns remain relevant: there is
still no hard real-time guarantee, deadline watchdog or scheduling qualification.

## Reproduction and remaining boundary

CPU command, from the repository root:

```bash
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m pytest \
  oscbf/dual_arm/tests \
  /mnt/data/isaac_so_arm101/src/isaac_so_arm101/bridge/tests -q --tb=short
```

Result: 91 passed, one existing TorchScript deprecation warning, 5.29 seconds.
For a new fault rehearsal, first prepare a fresh directory with the smoke module's
`--prepare`. Then use `--run --only handover_and_view_loss --fault-tick 60` or
`--run --only right_limited --fault-tick 90`. Preserve the registered fixture bytes;
never overwrite earlier result directories.

Isaac availability was checked again: CUDA unavailable, device count zero, JAX and
CBFpy absent from the Isaac venv. Actual Isaac articulation/renderer validation
remains unverified. The new adapter is opt-in; legacy AP scripts do not enable it
automatically. Real camera/range wiring, actuator limits, float32 behavior near
Piper barriers, intersample safety and missing-state watchdog behavior remain gates.

No teacher qualification, training, datasets, hardware/CAN commands, CLEAR change,
weight selection or historical benchmark rewrite occurred. Resume the live Isaac
execution gate when that runtime is available, before advancing to the dedicated
tangent teacher or usable-view qualification.
