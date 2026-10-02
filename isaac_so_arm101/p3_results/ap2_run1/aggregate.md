AP-2 driver table (STEP51). Executor = (o): wall-aware OSC, A = 0.30 (|v| 0.0140 m/s, 0.47 mm/step), K = 3, J6 free, barrier 5 %, x4 raster; student = retrained + D1d. Drive budget 150 steps from take-over (step 90), hold 60 after. PARTIAL-start = 0.10 < vf < 0.90 at take-over; HIDDEN-start excluded from every column but its own. Exit = the TRUE vf >= 0.90 (one step latent), on which the driver stops and the OSC holds at A = 0. False exit = the deployment detector (3 consecutive student claims) fired while driving before the true exit. Latch after exit = the (l) latch (10 claims, base-frame 10 mm) within 60 steps of the true exit, latch clock reset at the exit.

### Pooled over 3 seeds (the population to read)

| driver | PARTIAL n (H/C) | **success in 150** | t_exit med / p90 (steps) | exits after 150 | path to exit med (mm) | exec/cmd med (p10) | **false exits** (vf then) | latch after exit (delay med/p90) | CLEAR-start latch | HIDDEN-start exit | dvf on failures | turns med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 circle | 72 (15/297) | **0.278** (20) | 79 / 127 | 5 | 43.2 | 0.856 (0.522) | **0.722** (0.77) | 1.000 (9/9) | 1.000 | 0.000 | -0.053 | 0 |
| D2 spiral | 72 (14/298) | **0.278** (20) | 78 / 125 | 5 | 43.9 | 0.831 (0.531) | **0.736** (0.77) | 1.000 (9/9) | 1.000 | 0.000 | -0.051 | 0 |
| D3 cue-follower | 72 (15/297) | **0.264** (19) | 79 / 129 | 5 | 46.0 | 0.919 (0.780) | **0.750** (0.77) | 1.000 (9/13) | 1.000 | 0.000 | -0.020 | 10 |
| D3- sign control | 72 (14/298) | **0.181** (13) | 24 / 108 | 6 | 20.0 | 0.884 (0.737) | **0.722** (0.77) | 1.000 (9/9) | 1.000 | 0.000 | -0.016 | 12 |
| D4 memory ascent | 72 (14/298) | **0.319** (23) | 70 / 136 | 6 | 42.0 | 0.904 (0.701) | **0.806** (0.74) | 1.000 (9/9) | 1.000 | 0.000 | +0.055 | 0 |

### Per-seed spans (min-max over seeds), and the (o) co-primaries on the PARTIAL-start envs' driving steps

| driver | PARTIAL n per seed | success | exec/cmd med | false exits | latch after exit | in_view | LIVE-zone | band envs | inter-arm min (m) | r/r0 min / max |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 circle | 24/27/21 | 0.190-0.407 | 0.814-0.887 | 0.667-0.778 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24/27/27/21/21 | 0.418-0.433 | 0.931 / 1.062 |
| D2 spiral | 24/27/21 | 0.190-0.407 | 0.805-0.866 | 0.667-0.815 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24/27/27/21/21 | 0.418-0.431 | 0.931 / 1.064 |
| D3 cue-follower | 24/27/21 | 0.167-0.407 | 0.902-0.925 | 0.667-0.815 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24/27/27/21/21 | 0.419-0.434 | 0.931 / 1.053 |
| D3- sign control | 24/27/21 | 0.143-0.222 | 0.872-0.917 | 0.667-0.778 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24/27/27/21/21 | 0.427-0.435 | 0.931 / 1.068 |
| D4 memory ascent | 24/27/21 | 0.238-0.444 | 0.881-0.924 | 0.714-0.852 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24/27/27/21/21 | 0.432-0.437 | 0.931 / 1.053 |
