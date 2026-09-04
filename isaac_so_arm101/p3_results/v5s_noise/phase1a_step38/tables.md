
[1] PHASE 1a -- per condition, 3 seeds, vs D1r2n128 (non-overlap only)
| variant | cond | in_view (3 seeds) | vs cmp | tight<15 (3 seeds) | vs cmp | never-acq | LIVE / BRIDGE / PRIOR occupancy (mean) |
|---|---|---|---|---|---|---|---|
| P1a_student | static | 1.0000 / 1.0000 / 1.0000 | overlap | 0.9007 / 0.9087 / 0.8911 | overlap | 0.0000 / 0.0000 / 0.0000 | 1.000 / 0.000 / 0.000 |
| P1a_student | moving | 0.9600 / 0.9592 / 0.9626 | ABOVE | 0.5499 / 0.5524 / 0.5694 | overlap | 0.0000 / 0.0000 / 0.0000 | 0.900 / 0.051 / 0.049 |
| P1a_injector | static | 1.0000 / 1.0000 / 1.0000 | overlap | 0.9004 / 0.9096 / 0.8912 | overlap | 0.0000 / 0.0000 / 0.0000 | 0.677 / 0.323 / 0.000 |
| P1a_injector | moving | 0.9516 / 0.9575 / 0.9581 | overlap | 0.5461 / 0.5529 / 0.5678 | overlap | 0.0000 / 0.0000 / 0.0000 | 0.677 / 0.323 / 0.000 |
| P1a_unfed | static | 1.0000 | overlap | 0.9011 | overlap | 0.0000 | — |
| P1a_unfed | moving | 0.9520 | overlap | 0.5472 | overlap | 0.0000 | — |
comparator D1r2n128: static in_view (1.0, 1.0), tight (0.892, 0.909); moving in_view (0.952, 0.958), tight (0.547, 0.567)

[2] STUDENT on live frames (P1a_student), by TRUE range bin, post-settle, in-frustum steps; 3 seeds pooled
| cond | bin (m) | n steps | bearing err deg q50 / q95 | range err mm q50 / q95 (claimed) | claim frac | claim precision @10 mm | claimed & >10 mm (count) |
|---|---|---|---|---|---|---|---|
| static | 0.00-0.30 | 71185 | 0.13 / 0.30 | 1.1 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.30-0.40 | 193949 | 0.13 / 0.26 | 0.9 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.40-0.50 | 102670 | 0.14 / 0.29 | 1.1 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.50-0.70 | 1220 | 0.13 / 0.27 | 1.2 / 1.4 | 1.000 | 1.0000 | 0 |
  static ALL in-frustum: n=369024 bearing q50/q95 0.13/0.27 deg; out-of-frustum steps 0; claim frac out-of-frustum nan
| moving | 0.00-0.30 | 43847 | 0.14 / 0.42 | 1.1 / 1.4 | 0.998 | 0.9960 | 176 |
| moving | 0.30-0.40 | 171202 | 0.15 / 1.72 | 1.0 / 1.9 | 0.975 | 0.9638 | 6041 |
| moving | 0.40-0.50 | 122730 | 0.20 / 42.46 | 1.0 / 4.4 | 0.917 | 0.9012 | 11129 |
| moving | 0.50-0.70 | 13657 | 2.07 / 60.26 | 1.1 / 124.0 | 0.573 | 0.7097 | 2272 |
  moving ALL in-frustum: n=351436 bearing q50/q95 0.17/20.83 deg; out-of-frustum steps 17588; claim frac out-of-frustum 0.010

[3] P1a-gap (STATIC, blank 60 steps from dump step 300): (a) BRIDGE on vs (b) PRIOR-only, per seed (median over envs [p90])
| variant | seed | theta at gap start | max theta during gap | theta 30 steps after gap end | steps to theta<15 after reacq (never = n) | src during gap LIVE/BRIDGE/PRIOR | |Δθ| during gap vs start q50/q95 | RISE over gap |
|---|---|---|---|---|---|---|---|---|
  'rise' = max over the gap of (theta - theta at gap start): the DRIFT-AWAY component; convergence toward the target is a negative
  'P1a_student (no gap, control)' = the same seed, same targets, same steps 300-360 with the image intact
| P1a_gap_bridge | 12345 | 10.5 [15.1] | 12.4 [15.7] | 9.3 [16.6] | 0 [0] (never=0) | 0.00 / 1.00 / 0.00 | 7.6 / 14.2 (≤5°: 16%) | rise q50/q95 +1.2 / +8.6 (≤5°: 78%) |
| P1a_gap_bridge | 12346 | 10.2 [15.5] | 12.4 [15.8] | 9.8 [15.3] | 0 [0] (never=0) | 0.00 / 1.00 / 0.00 | 7.9 / 15.3 (≤5°: 20%) | rise q50/q95 +1.6 / +9.5 (≤5°: 78%) |
| P1a_gap_bridge | 12347 | 10.1 [14.8] | 11.9 [15.9] | 9.4 [15.9] | 0 [0] (never=0) | 0.00 / 1.00 / 0.00 | 7.0 / 14.3 (≤5°: 23%) | rise q50/q95 +1.0 / +7.8 (≤5°: 82%) |
| P1a_gap_prior | 12345 | 10.5 [15.1] | 15.9 [24.4] | 10.8 [18.4] | 0 [48] (never=0) | 0.00 / 0.00 / 1.00 | 8.2 / 14.3 (≤5°: 13%) | rise q50/q95 +6.9 / +14.3 (≤5°: 35%) |
| P1a_gap_prior | 12346 | 10.2 [15.5] | 16.7 [24.1] | 9.6 [15.3] | 0 [31] (never=0) | 0.00 / 0.00 / 1.00 | 7.8 / 14.6 (≤5°: 13%) | rise q50/q95 +6.6 / +14.6 (≤5°: 37%) |
| P1a_gap_prior | 12347 | 10.1 [14.9] | 15.1 [24.1] | 10.4 [17.6] | 0 [44] (never=0) | 0.00 / 0.00 / 1.00 | 8.0 / 17.6 (≤5°: 12%) | rise q50/q95 +6.2 / +17.6 (≤5°: 35%) |
| P1a_student | 12345 | 10.5 [15.1] | 12.5 [15.8] | 8.9 [16.3] | 0 [0] (never=0) | 1.00 / 0.00 / 0.00 | 7.7 / 14.2 (≤5°: 14%) | rise q50/q95 +1.4 / +8.9 (≤5°: 78%) |
| P1a_student | 12346 | 10.4 [15.5] | 12.4 [15.8] | 9.9 [15.1] | 0 [0] (never=0) | 1.00 / 0.00 / 0.00 | 7.7 / 15.5 (≤5°: 18%) | rise q50/q95 +1.5 / +9.6 (≤5°: 77%) |
| P1a_student | 12347 | 10.4 [14.8] | 11.9 [15.8] | 9.6 [15.8] | 0 [0] (never=0) | 1.00 / 0.00 / 0.00 | 7.1 / 14.3 (≤5°: 20%) | rise q50/q95 +1.0 / +7.6 (≤5°: 81%) |
