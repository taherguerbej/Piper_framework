# STEP83 — Session 2 complete: `wd1_wt0_seed1` trained, health clean, the seed-0 plateau replicated (descriptive only)

**2026-09-14 00:20, `dev/hw-mainset`, plan pins `951ff45a8`, HEAD `31879e43c` + uncommitted STEP82 rev 2. Launched by the operator's
"start" at 20:27 on 09-13 via `ap_phase_d_grid.py next --execute`; COMPLETE 23:59:35 (3.54 h), disjointness PASS, hashes written,
launcher exited, GPU free. Everything in §2 is DESCRIPTIVE ONLY under PHASE_B §8 "Phase D EXECUTION" item 5.**

## 1. Health (`p3_results/phaseD/health/wd1_wt0_seed1.json`, no implementation flags)

| item | seed 1 | seed 0 (STEP81) |
|---|---|---|
| wall / s per it | 3.54 h / 6.37 s | 4.03 h / 7.24 s |
| resets accepted, tries max | 29,315, 3 | 29,020, 4 |
| VRAM peak | 0.94 GB | 0.94 GB |
| episodes | 29,187 | 28,892 |
| buckets A / B / C, whole run | 0.376 / 0.084 / 0.540 | 0.370 / 0.082 / 0.548 |
| buckets A / B / C, last quarter | 0.369 / 0.081 / 0.551 | 0.367 / — / — |
| std final d0 / d1 | 0.231 / 0.067 | 0.240 / 0.039 |
| \|μ\| p50 on the 46,208 validation obs rows, \|μ\|/σ | 3.14, 13.6 | 3.46, 14.4 |
| entropy first → last | 2.83 → −1.33 | 2.83 → −1.85 |
| learning rate last | 1e-4 | 1.1e-4 |

The pace held 5.7–7.5 s/it all session; RAM available stayed at 4.3 GB (no extension-host growth this time).

## 2. Training dynamics (200-it blocks, from tfevents; read live during the session)

| block | reward | std d0 / d1 | entropy |
|---|---|---|---|
| 0–199 | 0.517 | 0.87 / 0.84 | +2.52 |
| 200–399 | 0.484 | 0.72 / 0.62 | +2.03 |
| 600–799 | 0.474 | 0.44 / 0.35 | +0.95 |
| 1000–1199 | 0.480 | 0.31 / 0.19 | −0.01 |
| 1400–1599 | 0.469 | 0.25 / 0.11 | −0.75 |
| 1800–1999 | ~0.46 | 0.24 / 0.07 | −1.2 |

Correct-stop fraction per 100-it block: 0.31–0.48, run mean 0.39, no trend; the false-stop block fraction swung 0.05–0.17 (partial
blocks, noise). Same shape as seed 0: the outcome sits where it started while exploration closes. Whether it is the same RULE (STEP81's
confidence-keyed two-mode heading) is not read here; the like-for-like comparison is the one-time `validate wd1_wt0` after seed 2.

## 3. State

`status`: wd1_wt0 seed0 COMPLETE, seed1 COMPLETE, seed2 NOT_STARTED, NOT_VALIDATED; everything else NOT_STARTED. **Next = Session 3:**
`ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0 --execute` → `wd1_wt0_seed2`, then the health readout
(`ap_phase_d_health.py p3_results/phaseD/grid_e0/wd1_wt0_seed2` — the argument is the DIRECTORY, not the name; I got that wrong once tonight).
Before the first `validate`: the §6.1 readout must be committed (still not built). Also owed: STEP82 rev 2 + this handoff uncommitted.
