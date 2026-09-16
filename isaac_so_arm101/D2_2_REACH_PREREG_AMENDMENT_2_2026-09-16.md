# D2-2 amendment 2 — two facts gate 6.1 surfaced (2026-09-16 20:12, before any D2-2 cell)

1. **Scenes.** The reacher observation group transplanted from Phase 1b carries `Unoise(±0.01)` terms with `enable_corruption=True`; they draw
   from the GLOBAL torch RNG, which is also the target-sampling stream, so with the group installed every scene of a seed changed (gate 6.1:
   start poses 3.64 rad apart, 91 stops differing). **Fix: `enable_corruption=False` on the reacher group in D2-2.** v5-R is evaluated on
   noise-free right-arm proprioception (zero-mean training-time corruption; in-distribution without it). Scenes then match D2-1c.
2. **The right arm's hold under v5-R's term sags.** Commanding COMP through the J5 bridge term leaves joints 2–3 ~0.10 / 0.08 rad below REST
   by k = 100 (the bridge's anti-windup lead cap limits how far a command may lead the measured position; a static compensated command cannot
   hold against gravity the way the exogenous term did). **Gate 6.1 right-arm clause becomes: joints 1, 4, 6 ≤ 0.02 rad vs D2-1c; joints 2–3
   ≤ 0.15 rad (bridge sag, stated); joint 5 = 0.70 (amendment 1).** The D2 − OFF axis shares the hold, so it is unaffected; D2-2's search is
   its own (comparison to frozen D2 cells descriptive), as amendment 1 already said. Everything else unchanged.
