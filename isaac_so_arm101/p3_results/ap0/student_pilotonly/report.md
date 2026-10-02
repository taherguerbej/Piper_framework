# AP-0 -- the frozen student under leaves

Student `phaseC_seed20260902_selected.pt`; T_range 0.9, T_none 0.1, correct = 3-D error <= 10.0 mm.

### pilot TEST split, < 1.0 m (the reference calibration; sphere occluder, LD-1-fixed labels) -- n 403 (CLEAR / PARTIAL / HIDDEN [257, 52, 94])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.000 | 0.001 | +0.001 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.170 | 0.228 | +0.058 | 0.000 | 0.000 |
| [0.2, 0.3) | 4 | 0.228 | 0.254 | +0.026 | 0.000 | 0.000 |
| [0.3, 0.4) | 6 | 0.372 | 0.416 | +0.044 | 0.000 | 0.000 |
| [0.4, 0.5) | 7 | 0.442 | 0.487 | +0.046 | 0.000 | 0.143 |
| [0.5, 0.6) | 10 | 0.550 | 0.587 | +0.038 | 0.000 | 0.400 |
| [0.6, 0.7) | 8 | 0.646 | 0.729 | +0.083 | 0.000 | 0.875 |
| [0.7, 0.8) | 7 | 0.740 | 0.757 | +0.016 | 0.000 | 0.714 |
| [0.8, 0.9) | 6 | 0.846 | 0.757 | -0.089 | 0.000 | 0.833 |
| [0.9, 1.0] | 257 | 0.999 | 0.996 | -0.003 | 0.984 | 0.996 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 95 | 0.002 | 0.000 | 0.002 |
| [0.1, 0.2) | 1 | 0.195 | 0.000 | 0.245 |
| [0.2, 0.3) | 5 | 0.220 | 0.000 | 0.231 |
| [0.3, 0.4) | 4 | 0.365 | 0.000 | 0.315 |
| [0.4, 0.5) | 5 | 0.438 | 0.200 | 0.435 |
| [0.5, 0.6) | 14 | 0.554 | 0.143 | 0.525 |
| [0.6, 0.7) | 8 | 0.673 | 0.750 | 0.705 |
| [0.7, 0.8) | 12 | 0.759 | 0.917 | 0.734 |
| [0.8, 0.9) | 6 | 0.881 | 1.000 | 0.817 |
| [0.9, 1.0] | 253 | 1.000 | 0.996 | 1.000 |

ECE 0.0348.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 84 | 29.76 | 140.16 |
| [0.1, 0.2) | 4 | 2.31 | 5.11 |
| [0.2, 0.3) | 4 | 1.48 | 3.88 |
| [0.3, 0.4) | 6 | 2.18 | 2.88 |
| [0.4, 0.5) | 7 | 0.96 | 1.97 |
| [0.5, 0.6) | 10 | 0.93 | 1.27 |
| [0.6, 0.7) | 8 | 0.72 | 1.43 |
| [0.7, 0.8) | 7 | 0.65 | 1.11 |
| [0.8, 0.9) | 6 | 0.40 | 1.33 |
| [0.9, 1.0) | 257 | 0.20 | 0.38 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 257 | 0.114 | 0.261 | 0.996 |
| PARTIAL | 52 | 0.518 | 1.863 | 0.565 |
| HIDDEN | 94 | 20.466 | 157.005 | 0.001 |

Claims at T_range 0.9: n 253 (by regime [253, 0, 0]), precision at 10 mm **0.9960**, false 1 (by regime [1, 0, 0]), recall on CLEAR 0.984; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 1.21 / 2.93 mm.

Gates: |gap| < 0.1 on 3 judged bins -> **PASS** (worst 0.038); PARTIAL bearing median 0.518 deg (n 52) < 2.0 -> **PASS**.

## Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_test_lt1m | 403 | [257, 52, 94] | 253 | 0.9960 | [1, 0, 0] | 0.984 | 1.21 / 2.93 | 0.518 / 1.863 | 0.001 | 0.0000 | 0.0348 | 0.038 | PASS | PASS |

## Spot-check (GT white +, student gold +, 6x)

Wall-clock 2 s.
