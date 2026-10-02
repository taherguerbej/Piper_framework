AP-2 driver table (STEP51). Executor = (o): wall-aware OSC, A = 0.30 (|v| 0.0140 m/s, 0.47 mm/step), K = 3, J6 free, barrier 5 %, x4 raster; student = retrained + D1d. Scored at the pinned horizon of 150 steps from take-over (step 90); the drive continues to 300 steps (information column), hold 60 after. PARTIAL-start = 0.10 < vf < 0.90 at take-over; HIDDEN-start excluded from every column but its own. Exit = the TRUE vf >= 0.90 (one step latent), on which the driver stops and the OSC holds at A = 0. False exit = the deployment detector (3 consecutive student claims) fired while driving before the true exit, within the horizon; 'would-be latch' = the error the (l) latch would have taken there (mean of the next 10 estimated points vs the truth). Latch after exit = the (l) latch (10 claims, base-frame 10 mm) within 60 steps of the true exit, latch clock reset at the exit.

### Pooled over 3 seeds (the population to read)

| driver | PARTIAL n (H/C) | **success in 150** | of which in the take-over transient (≤ 15) / beyond | success beyond the transient | success in 300 | t_exit med / p90 (steps) | path to exit med (mm) | exec/cmd med (p10) | **false exits** (vf then) | would-be latch err med / p90 (mm), > 20 mm | latch after exit (delay med/p90) | CLEAR-start latch | HIDDEN-start exit | dvf on failures | turns med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 circle | 72 (15/297) | **0.278** (20) | 5 / 15 | 0.224 | 0.417 (30) | 79 / 127 | 43.2 | 0.824 (0.562) | **0.722** (0.77) | 5.4 / 10.5, 0.04 | 1.000 (9/9) | 1.000 | 0.067 | -0.053 | 0 |
| D2 spiral | 73 (14/297) | **0.288** (21) | 5 / 16 | 0.235 | 0.466 (34) | 75 / 124 | 42.5 | 0.845 (0.564) | **0.726** (0.77) | 5.5 / 11.5, 0.04 | 0.952 (9/9) | 1.000 | 0.000 | -0.051 | 0 |
| D3 cue-follower | 72 (14/298) | **0.264** (19) | 5 / 14 | 0.209 | 0.333 (24) | 78 / 128 | 46.0 | 0.891 (0.735) | **0.750** (0.77) | 5.9 / 11.4, 0.04 | 1.000 (9/13) | 1.000 | 0.000 | -0.014 | 20 |
| D3- sign control | 72 (15/297) | **0.181** (13) | 5 / 8 | 0.119 | 0.306 (22) | 24 / 108 | 20.0 | 0.844 (0.661) | **0.722** (0.77) | 5.9 / 12.1, 0.08 | 1.000 (9/9) | 1.000 | 0.067 | -0.017 | 20 |
| D4 memory ascent | 73 (14/297) | **0.342** (25) | 5 / 20 | 0.294 | 0.562 (41) | 70 / 140 | 42.1 | 0.857 (0.604) | **0.795** (0.74) | 6.3 / 10.7, 0.03 | 0.960 (9/9) | 1.000 | 0.000 | +0.055 | 3 |
| D5 greedy oracle | 73 (14/297) | **0.384** (28) | 6 / 22 | 0.328 | 0.575 (42) | 67 / 137 | 41.6 | 0.883 (0.487) | **0.795** (0.74) | 6.2 / 11.3, 0.05 | 0.964 (9/9) | 1.000 | 0.071 | +0.083 | 0 |

### Per-seed spans (min-max over seeds), and the (o) co-primaries on the PARTIAL-start envs' driving steps

| driver | PARTIAL n per seed | success | exec/cmd med | false exits | latch after exit | in_view | LIVE-zone | band envs | inter-arm min (m) | r/r0 min / max |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 circle | 24/27/21 | 0.190-0.407 | 0.812-0.874 | 0.667-0.778 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24, 27/27, 21/21 | 0.411-0.419 | 0.918 / 1.063 |
| D2 spiral | 24/28/21 | 0.190-0.429 | 0.800-0.870 | 0.667-0.786 | 0.917-1.000 | 1.000-1.000 | 0.984-0.996 | 24/24, 28/28, 21/21 | 0.400-0.411 | 0.917 / 1.065 |
| D3 cue-follower | 24/27/21 | 0.167-0.407 | 0.834-0.909 | 0.667-0.815 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24, 27/27, 21/21 | 0.418-0.428 | 0.917 / 1.056 |
| D3- sign control | 24/27/21 | 0.143-0.222 | 0.795-0.881 | 0.667-0.778 | 1.000-1.000 | 1.000-1.000 | 1.000-1.000 | 24/24, 27/27, 21/21 | 0.418-0.434 | 0.918 / 1.068 |
| D4 memory ascent | 24/28/21 | 0.238-0.500 | 0.793-0.888 | 0.714-0.833 | 0.929-1.000 | 1.000-1.000 | 0.995-1.000 | 24/24, 28/28, 21/21 | 0.416-0.435 | 0.918 / 1.056 |
| D5 greedy oracle | 24/28/21 | 0.292-0.429 | 0.777-0.923 | 0.762-0.821 | 0.917-1.000 | 1.000-1.000 | 0.998-1.000 | 24/24, 28/28, 21/21 | 0.419-0.422 | 0.917 / 1.056 |

### A/A against run 1 (`p3_results/ap2_run1`, same configuration, scored at 150) — pooled successes and false exits

| driver | run 1 success | run 2 success | run 1 false exits | run 2 false exits | run 1 PARTIAL n per seed | run 2 |
|---|---|---|---|---|---|---|
| D1 circle | 20/72 = 0.278 | 20/72 = 0.278 | 0.722 | 0.722 | 24/27/21 | 24/27/21 |
| D2 spiral | 20/72 = 0.278 | 21/73 = 0.288 | 0.736 | 0.726 | 24/27/21 | 24/28/21 |
| D3 cue-follower | 19/72 = 0.264 | 19/72 = 0.264 | 0.750 | 0.750 | 24/27/21 | 24/27/21 |
| D3- sign control | 13/72 = 0.181 | 13/72 = 0.181 | 0.722 | 0.722 | 24/27/21 | 24/27/21 |
| D4 memory ascent | 23/72 = 0.319 | 25/73 = 0.342 | 0.806 | 0.795 | 24/27/21 | 24/28/21 |
