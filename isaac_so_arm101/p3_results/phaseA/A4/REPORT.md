# A4 bars — circle, student frame vs true frame (PREREG 2026-09-13)

- seed 12345: obs_v1 rows (361, 128, 17), stop_run_checked True, mismatches 0
- seed 12346: obs_v1 rows (361, 128, 17), stop_run_checked True, mismatches 0
- seed 12347: obs_v1 rows (361, 128, 17), stop_run_checked True, mismatches 0

## bar 1 — direction angle true vs student basis, driving rows, by src
| seed | src | n | p50 deg | p95 deg | max deg |
|---|---|---|---|---|---|
| 12345 | LIVE | 17272 | 0.8232 | 22.89 | 108.5 |
| 12345 | BRIDGE | 5486 | 3.908 | 63.2 | 108.5 |
| 12345 | PRIOR | 6533 | 8.444 | 24.05 | 65.43 |
| 12346 | LIVE | 16058 | 0.7163 | 12.23 | 163.6 |
| 12346 | BRIDGE | 5176 | 8.646 | 61.45 | 166.1 |
| 12346 | PRIOR | 5964 | 7.237 | 21.9 | 36.18 |
| 12347 | LIVE | 16456 | 0.653 | 36.18 | 114.7 |
| 12347 | BRIDGE | 4922 | 3.11 | 53.99 | 114.8 |
| 12347 | PRIOR | 4404 | 5.94 | 20.91 | 44.83 |

LIVE p95 (worst seed) = 36.18 deg vs bar 6.0 -> **FAIL**

## bars 2-3 — displacement and constraint activity (student | true)
| seed | dop med mm S | T | cbf_env mean S | T | wall ratio S | T | n_walls S | T |
|---|---|---|---|---|---|---|---|---|
| 12345 | 0.5862 | 0.5476 | 0.3286 | 0.3125 | 0.7373 | 0.7229 | 0.1924 | 0.2061 |
| 12346 | 0.6268 | 0.6208 | 0.3622 | 0.3379 | 0.6882 | 0.6626 | 0.1643 | 0.1623 |
| 12347 | 0.5693 | 0.5667 | 0.3471 | 0.3429 | 0.6492 | 0.6367 | 0.185 | 0.2012 |

## bar 4 — paired outcome, student - true, 384 scenes
| endpoint | n | S-only | T-only | net | delta pp | Tango lo | Tango hi | NI p (M=0.03) | non-inferior |
|---|---|---|---|---|---|---|---|---|---|
| correct_stop_at_300 | 384 | 8 | 19 | -11 | -2.865 | -5.781 | -0.2277 | 0.46 | no |
| true_clear_at_300 | 384 | 7 | 21 | -14 | -3.646 | -6.625 | -1.014 | 0.6845 | no |

## Verdict: bar 1 FAIL, bar 4 FAIL -> **DO NOT ADOPT the student frame**
