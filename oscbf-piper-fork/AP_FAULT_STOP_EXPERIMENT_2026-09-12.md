# Registered fault-stop experiment

Run two bounded, deterministic stale-state injections using existing, unchanged
trial03 fixtures: `handover_and_view_loss` at tick 60 (during frozen reaching), and
`right_limited` at tick 90 (near the inter-arm constraint). Use separate workers,
N=1, inherited CPU-thread settings. No controller/margin/gain changes.

At the registered tick, supply an expired state timestamp with the currently measured
joint vector. The normal executor must reject the stale state and latch its existing
fault; no policy-command fallback is allowed. Observe at most 20 extra physics ticks
under its single measured-position stop target. Log measured q/velocity, model
barriers, simulator inter-arm distance and range throughout. Terminate observation
on any existing model/range/penetration failure criterion. Record ending velocity
without inventing an operational stopping-speed or hardware guarantee.

These two cases characterize the implemented stop response in this plant. They do
not establish invariance for arbitrary momentum, missing measurements or other
actuators. Preserve the injected fault as a fault in the normal result schema; do
not relabel it a successful reaching episode.

The first stop-path audit exposed reuse of the expired input vector. Before the final
replay, replace that with an independent fresh backend read and add old-pose versus
fresh-pose CPU regressions. Repeat the same two registered injections in fresh `_v2`
directories; retain the original traces. No motion gains or margins change.
