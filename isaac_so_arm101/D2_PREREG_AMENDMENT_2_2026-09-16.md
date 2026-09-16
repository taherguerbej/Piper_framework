# D2_PREREG amendment 2 — the return schedule and the store's deployability filter, both sized from the as-registered run's MECHANICS (2026-09-16, recorded before the rerun; the as-registered run is kept and scored as run)

**What the as-registered cells showed (best_seed22345/22346, `[d2]` log lines and `per_env.q_left`):** the hold path drives the arm toward
`q_best` correctly, but at the emulated deployment bridge's joint-rate limit — max joint delta **0.0048 rad/decision, identical to the search
phase** — so the pre-registered 90-decision return covers ≤ 0.43 rad, while timeouts end **p50 0.77–0.88 rad, p90 1.45, max 1.78 rad** from
BEST (steps needed: p50 ~170, p90 ~300, max 370). Envs within reach converge (0.45 → 0.016 rad); the rest run out of window (8/60 reached).
This is decision-rule branch (i) — a mechanical finding about the return, not about BEST or verify — and it sizes the fix.
Separately, **16/60 and 7/58 BEST poses lie outside the action envelope** (`|(q − c)/s| > 1` on some joint; max 1.36): reachable under the
OSC's joint limits during search, **uncommandable** through the hold path (the clamp sends the arm to the envelope boundary — env 8 diverged
0.34 → 0.80 rad). The real bridge has the same envelope, so such frames are not deployable BEST candidates.

**Amendment (both arms, one axis unchanged):**
1. Return window **90 → 400 decisions** (`--d2-return-steps 400`), sized to the maximum observed travel at the measured rate plus margin.
   Settle 30 and verify 60 unchanged. Total rows 300 + 400 + 30 + 60 = 790.
2. The BEST store (and the fallback store) **admits only frames whose joint vector is inside the action envelope**; the number of otherwise
   qualifying frames excluded per env is logged (`d2_store_excluded`) and reported. `inplace` is unaffected (its target is the current pose).
3. `d2_return_reached` keeps the 0.02 rad criterion; the camera displacement vs the BEST frame is reported beside it (descriptive).

Everything else in the frozen document (sha `2e86529d…f3f8`) is unchanged: store rule, verify criterion, primary, veto, effect floor, decision
rule. The as-registered run (`p3_results/d2_2026-09-16/{best,inplace}_seed*`, 90-step return) is scored and reported as **D2-1 as registered:
NOT supported, branch (i)**; the amended rerun is **D2-1a**.
