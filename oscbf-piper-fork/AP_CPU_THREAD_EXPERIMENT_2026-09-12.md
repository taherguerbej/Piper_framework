# Bounded CPU-thread experiment

Registered before the following runs. The unresolved trial06 handover callback exceeds
16.67 ms four times; its measured policy and safety time both rise on inference ticks.
A fresh worker reports 20 PyTorch intra-op threads. Hypothesis: the small feed-forward
policy oversubscribes CPU work needed by the controller.

Compare exactly two settings, 20 and 1 PyTorch intra-op threads, in separate standalone
workers. Run only the already registered `handover_and_view_loss` fixture, N=1,
120 physics ticks, using byte-identical trial03 fixtures. Preserve the filter, policy,
weights, scene, commands, gains, range band and safety margins. Do not change CPU
thread counts inside reusable controller/library classes or other running processes.
Record selected fixtures and actual thread counts before physics. Compare full-callback
times, deadline overruns, constraint residuals, measured barriers and trajectories.
This is a bounded controller timing experiment, not a hard real-time guarantee.

The new smoke CLI exposes `--only` and `--cpu-threads`; omitted thread settings inherit
the worker environment. All earlier results and failing timing traces remain intact.

## Observed result

Both conditions completed 120 ticks without overruns, with identical commanded and
measured trajectories. Maximum callback time was 3.54 ms (20 threads) and 4.15 ms
(one thread). The earlier timing spikes were not reproduced, so the causal hypothesis
is not established and the inherited default is unchanged. Full data:
`artifacts/ap_cpu_threads_comparison_2026-09-12.json`.
