# D2-2 amendment 3 — the reach window is a rate-limited approach; 300 decisions is too short (2026-09-16 20:33, recorded from the first as-registered cell, before the rerun)

`d2_seed22345` (as registered, reach 300): 102/128 latched (72 search stops + 30 verified returns; latch estimate error p50 2.6 / max 14 mm),
reach success given latch **33/102**. The EE-to-target error falls at ~1 mm/decision from 316 mm — v5-R's commands go through the deployment
bridge at 0.15 rad/s, and from REST the approach is a multi-second move — reaching p50 24.8 mm at t = +299 with **60 % inside 30 mm and all
41 remaining envs still converging (0 stalled)**, needing p50 39 / p90 76 more decisions plus the 30-step hold. Successes cluster at
t ≈ 265. This is a schedule-sizing error of the pre-registration, of the same kind as D2 amendment 2 (the return window), not a property
of the reacher. **Amendment: `--d2-reach-steps 600`** (300 + 400 + 30 + 60 + 600 = 1390 rows < the 60 s episode's 1800). The as-registered
run (`d2_2_reach_2026-09-16`, reach 300) is kept and scored as run; the rerun is **D2-2a** (`d2_2a_reach600_2026-09-16`). Nothing else changes.
