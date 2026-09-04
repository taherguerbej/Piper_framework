
[1] PHASE 1a -- per condition, 3 seeds, vs D1r2n128 (non-overlap only)
| variant | cond | in_view (3 seeds) | vs cmp | tight<15 (3 seeds) | vs cmp | never-acq | LIVE / BRIDGE / PRIOR occupancy (mean) |
|---|---|---|---|---|---|---|---|
| P1a_student | static | 1.0000 / 1.0000 / 1.0000 | overlap | 0.9007 / 0.9087 / 0.8911 | overlap | 0.0000 / 0.0000 / 0.0000 | 1.000 / 0.000 / 0.000 |
| P1a_student | moving | 0.9600 / 0.9592 / 0.9626 | ABOVE | 0.5499 / 0.5524 / 0.5694 | overlap | 0.0000 / 0.0000 / 0.0000 | 0.900 / 0.051 / 0.049 |
| B0_border | static | 1.0000 / 1.0000 / 1.0000 | overlap | 0.9014 / 0.9097 / 0.8913 | overlap | 0.0000 / 0.0000 / 0.0000 | 1.000 / 0.000 / 0.000 |
| B0_border | moving | 0.9534 / 0.9614 / 0.9612 | overlap | 0.5430 / 0.5487 / 0.5673 | overlap | 0.0000 / 0.0000 / 0.0000 | 0.803 / 0.104 / 0.093 |
comparator D1r2n128: static in_view (1.0, 1.0), tight (0.892, 0.909); moving in_view (0.952, 0.958), tight (0.547, 0.567)

[2] STUDENT on live frames (P1a_student), by TRUE range bin, post-settle, in-frustum steps; 3 seeds pooled
| cond | bin (m) | n steps | bearing err deg q50 / q95 | range err mm q50 / q95 (claimed) | claim frac | claim precision @10 mm | claimed & >10 mm (count) |
|---|---|---|---|---|---|---|---|
| static | 0.00-0.30 | 71189 | 0.13 / 0.30 | 1.1 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.30-0.40 | 193959 | 0.13 / 0.26 | 0.9 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.40-0.50 | 102655 | 0.14 / 0.29 | 1.1 / 1.4 | 1.000 | 1.0000 | 0 |
| static | 0.50-0.70 | 1221 | 0.13 / 0.26 | 1.2 / 1.4 | 1.000 | 1.0000 | 0 |
  static ALL in-frustum: n=369024 bearing q50/q95 0.13/0.27 deg; out-of-frustum steps 0; claim frac out-of-frustum nan
| moving | 0.00-0.30 | 43411 | 0.14 / 0.44 | 1.1 / 1.4 | 0.999 | 0.9958 | 181 |
| moving | 0.30-0.40 | 170129 | 0.15 / 1.70 | 1.0 / 1.9 | 0.976 | 0.9631 | 6126 |
| moving | 0.40-0.50 | 122903 | 0.20 / 41.84 | 1.0 / 4.5 | 0.918 | 0.8978 | 11533 |
| moving | 0.50-0.70 | 13921 | 1.74 / 60.43 | 1.1 / 112.1 | 0.587 | 0.7124 | 2349 |
  moving ALL in-frustum: n=350364 bearing q50/q95 0.17/16.56 deg; out-of-frustum steps 18660; claim frac out-of-frustum 0.011

[3] P1a-gap (STATIC, blank 60 steps from dump step 300): (a) BRIDGE on vs (b) PRIOR-only, per seed (median over envs [p90])
| variant | seed | theta at gap start | max theta during gap | theta 30 steps after gap end | steps to theta<15 after reacq (never = n) | src during gap LIVE/BRIDGE/PRIOR | |Δθ| during gap vs start q50/q95 | RISE over gap |
|---|---|---|---|---|---|---|---|---|
  'rise' = max over the gap of (theta - theta at gap start): the DRIFT-AWAY component; convergence toward the target is a negative
  'P1a_student (no gap, control)' = the same seed, same targets, same steps 300-360 with the image intact
