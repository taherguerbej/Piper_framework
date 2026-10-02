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

### K3 (p3_results/ap0/leaf_k3/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [230, 62, 8])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 8 | 0.011 | 0.001 | -0.010 | 0.000 | 0.000 |
| [0.1, 0.2) | 1 | 0.162 | 0.033 | -0.129 | 0.000 | 0.000 |
| [0.2, 0.3) | 7 | 0.260 | 0.397 | +0.137 | 0.000 | 0.000 |
| [0.3, 0.4) | 10 | 0.332 | 0.394 | +0.061 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.431 | 0.781 | +0.351 | 0.333 | 0.333 |
| [0.5, 0.6) | 6 | 0.554 | 0.556 | +0.003 | 0.000 | 0.333 |
| [0.6, 0.7) | 10 | 0.646 | 0.781 | +0.135 | 0.200 | 0.600 |
| [0.7, 0.8) | 8 | 0.749 | 0.822 | +0.073 | 0.250 | 0.750 |
| [0.8, 0.9) | 17 | 0.850 | 0.870 | +0.020 | 0.529 | 0.824 |
| [0.9, 1.0] | 230 | 0.995 | 0.963 | -0.032 | 0.883 | 0.965 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 14 | 0.013 | 0.000 | 0.143 |
| [0.1, 0.2) | 1 | 0.124 | 0.000 | 0.300 |
| [0.2, 0.3) | 3 | 0.274 | 0.000 | 0.300 |
| [0.3, 0.4) | 1 | 0.338 | 0.000 | 0.306 |
| [0.4, 0.5) | 3 | 0.453 | 0.333 | 0.501 |
| [0.5, 0.6) | 7 | 0.563 | 0.286 | 0.611 |
| [0.6, 0.7) | 6 | 0.630 | 0.167 | 0.595 |
| [0.7, 0.8) | 17 | 0.768 | 0.412 | 0.796 |
| [0.8, 0.9) | 31 | 0.855 | 0.903 | 0.840 |
| [0.9, 1.0] | 217 | 0.981 | 0.977 | 0.983 |

ECE 0.0502.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 8 | 14.21 | 24.64 |
| [0.1, 0.2) | 1 | 7.26 | 7.26 |
| [0.2, 0.3) | 7 | 3.81 | 11.72 |
| [0.3, 0.4) | 10 | 4.24 | 26.19 |
| [0.4, 0.5) | 3 | 2.33 | 3.68 |
| [0.5, 0.6) | 6 | 2.19 | 9.64 |
| [0.6, 0.7) | 10 | 1.67 | 2.37 |
| [0.7, 0.8) | 8 | 1.70 | 2.72 |
| [0.8, 0.9) | 17 | 1.31 | 1.96 |
| [0.9, 1.0) | 230 | 0.55 | 1.17 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 230 | 0.284 | 0.754 | 0.963 |
| PARTIAL | 62 | 1.107 | 9.076 | 0.671 |
| HIDDEN | 8 | 8.057 | 16.098 | 0.001 |

Claims at T_range 0.9: n 217 (by regime [203, 14, 0]), precision at 10 mm **0.9770**, false 5 (by regime [4, 1, 0]), recall on CLEAR 0.883; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.87 / 9.19 mm.

Gates: |gap| < 0.1 on 4 judged bins -> **FAIL** (worst 0.135; failing: [0.6,0.7) gap +0.135 n 10); PARTIAL bearing median 1.107 deg (n 62) < 2.0 -> **PASS**.

### K6 (p3_results/ap0/leaf_k6/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [186, 93, 21])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 21 | 0.020 | 0.002 | -0.018 | 0.000 | 0.000 |
| [0.1, 0.2) | 3 | 0.151 | 0.007 | -0.144 | 0.000 | 0.000 |
| [0.2, 0.3) | 9 | 0.263 | 0.281 | +0.018 | 0.000 | 0.000 |
| [0.3, 0.4) | 9 | 0.340 | 0.277 | -0.063 | 0.000 | 0.000 |
| [0.4, 0.5) | 5 | 0.448 | 0.570 | +0.123 | 0.200 | 0.200 |
| [0.5, 0.6) | 12 | 0.559 | 0.499 | -0.060 | 0.000 | 0.333 |
| [0.6, 0.7) | 14 | 0.656 | 0.690 | +0.034 | 0.000 | 0.500 |
| [0.7, 0.8) | 12 | 0.744 | 0.678 | -0.066 | 0.250 | 0.667 |
| [0.8, 0.9) | 28 | 0.862 | 0.781 | -0.081 | 0.214 | 0.714 |
| [0.9, 1.0] | 187 | 0.991 | 0.889 | -0.102 | 0.588 | 0.882 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 30 | 0.007 | 0.000 | 0.094 |
| [0.1, 0.2) | 1 | 0.167 | 0.000 | 0.286 |
| [0.2, 0.3) | 8 | 0.259 | 0.000 | 0.370 |
| [0.3, 0.4) | 4 | 0.355 | 0.250 | 0.491 |
| [0.4, 0.5) | 10 | 0.456 | 0.400 | 0.707 |
| [0.5, 0.6) | 14 | 0.566 | 0.143 | 0.674 |
| [0.6, 0.7) | 27 | 0.658 | 0.481 | 0.792 |
| [0.7, 0.8) | 33 | 0.754 | 0.667 | 0.879 |
| [0.8, 0.9) | 53 | 0.859 | 0.868 | 0.955 |
| [0.9, 1.0] | 120 | 0.960 | 0.975 | 0.977 |

ECE 0.0641.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 21 | 22.59 | 48.74 |
| [0.1, 0.2) | 3 | 18.76 | 31.51 |
| [0.2, 0.3) | 9 | 4.30 | 6.91 |
| [0.3, 0.4) | 9 | 3.54 | 16.11 |
| [0.4, 0.5) | 5 | 2.92 | 4.40 |
| [0.5, 0.6) | 12 | 2.02 | 3.28 |
| [0.6, 0.7) | 14 | 2.07 | 3.09 |
| [0.7, 0.8) | 12 | 1.81 | 3.11 |
| [0.8, 0.9) | 28 | 1.15 | 2.41 |
| [0.9, 1.0) | 187 | 0.82 | 1.60 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 186 | 0.443 | 0.992 | 0.888 |
| PARTIAL | 93 | 1.104 | 7.500 | 0.586 |
| HIDDEN | 21 | 11.450 | 35.976 | 0.002 |

Claims at T_range 0.9: n 120 (by regime [109, 11, 0]), precision at 10 mm **0.9750**, false 3 (by regime [2, 1, 0]), recall on CLEAR 0.586; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.84 / 12.93 mm.

Gates: |gap| < 0.1 on 6 judged bins -> **FAIL** (worst 0.102; failing: [0.9,1.0) gap -0.102 n 187); PARTIAL bearing median 1.104 deg (n 93) < 2.0 -> **PASS**.

### K10 (p3_results/ap0/leaf_k10/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [134, 131, 35])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 35 | 0.020 | 0.001 | -0.019 | 0.000 | 0.000 |
| [0.1, 0.2) | 7 | 0.146 | 0.023 | -0.122 | 0.000 | 0.000 |
| [0.2, 0.3) | 14 | 0.256 | 0.192 | -0.064 | 0.000 | 0.000 |
| [0.3, 0.4) | 11 | 0.334 | 0.170 | -0.164 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.475 | 0.477 | +0.003 | 0.000 | 0.667 |
| [0.5, 0.6) | 22 | 0.559 | 0.415 | -0.144 | 0.000 | 0.273 |
| [0.6, 0.7) | 22 | 0.655 | 0.584 | -0.071 | 0.000 | 0.455 |
| [0.7, 0.8) | 16 | 0.742 | 0.593 | -0.149 | 0.000 | 0.438 |
| [0.8, 0.9) | 35 | 0.856 | 0.658 | -0.197 | 0.057 | 0.686 |
| [0.9, 1.0] | 135 | 0.983 | 0.774 | -0.209 | 0.274 | 0.733 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 52 | 0.009 | 0.000 | 0.096 |
| [0.1, 0.2) | 5 | 0.142 | 0.000 | 0.249 |
| [0.2, 0.3) | 10 | 0.256 | 0.000 | 0.420 |
| [0.3, 0.4) | 16 | 0.335 | 0.125 | 0.596 |
| [0.4, 0.5) | 20 | 0.446 | 0.350 | 0.682 |
| [0.5, 0.6) | 37 | 0.549 | 0.378 | 0.801 |
| [0.6, 0.7) | 43 | 0.650 | 0.465 | 0.889 |
| [0.7, 0.8) | 41 | 0.750 | 0.805 | 0.901 |
| [0.8, 0.9) | 37 | 0.851 | 0.892 | 0.942 |
| [0.9, 1.0] | 39 | 0.941 | 1.000 | 0.984 |

ECE 0.0977.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 35 | 18.30 | 55.34 |
| [0.1, 0.2) | 7 | 9.93 | 30.69 |
| [0.2, 0.3) | 14 | 6.01 | 17.84 |
| [0.3, 0.4) | 11 | 3.80 | 22.67 |
| [0.4, 0.5) | 3 | 1.01 | 2.04 |
| [0.5, 0.6) | 22 | 2.68 | 4.75 |
| [0.6, 0.7) | 22 | 2.35 | 3.42 |
| [0.7, 0.8) | 16 | 2.16 | 3.00 |
| [0.8, 0.9) | 35 | 1.20 | 3.08 |
| [0.9, 1.0) | 135 | 1.04 | 2.02 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 134 | 0.553 | 1.281 | 0.775 |
| PARTIAL | 131 | 1.254 | 8.852 | 0.468 |
| HIDDEN | 35 | 10.419 | 33.392 | 0.001 |

Claims at T_range 0.9: n 39 (by regime [37, 2, 0]), precision at 10 mm **1.0000**, false 0 (by regime [0, 0, 0]), recall on CLEAR 0.276; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 4.69 / 16.99 mm.

Gates: |gap| < 0.1 on 8 judged bins -> **FAIL** (worst 0.209; failing: [0.3,0.4) gap -0.164 n 11; [0.5,0.6) gap -0.144 n 22; [0.7,0.8) gap -0.149 n 16; [0.8,0.9) gap -0.197 n 35; [0.9,1.0) gap -0.209 n 135); PARTIAL bearing median 1.254 deg (n 131) < 2.0 -> **PASS**.

### sphere (p3_results/ap0/sphere/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [185, 54, 61])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 61 | 0.000 | 0.002 | +0.002 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.160 | 0.214 | +0.055 | 0.000 | 0.000 |
| [0.2, 0.3) | 6 | 0.223 | 0.205 | -0.018 | 0.000 | 0.000 |
| [0.3, 0.4) | 8 | 0.339 | 0.482 | +0.143 | 0.000 | 0.000 |
| [0.4, 0.5) | 6 | 0.445 | 0.570 | +0.125 | 0.000 | 0.667 |
| [0.5, 0.6) | 4 | 0.564 | 0.546 | -0.019 | 0.000 | 0.250 |
| [0.6, 0.7) | 9 | 0.644 | 0.728 | +0.084 | 0.000 | 0.667 |
| [0.7, 0.8) | 8 | 0.739 | 0.793 | +0.054 | 0.125 | 1.000 |
| [0.8, 0.9) | 8 | 0.863 | 0.809 | -0.054 | 0.250 | 0.750 |
| [0.9, 1.0] | 186 | 0.998 | 0.994 | -0.004 | 0.978 | 1.000 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 63 | 0.003 | 0.000 | 0.007 |
| [0.1, 0.2) | 2 | 0.196 | 0.000 | 0.218 |
| [0.2, 0.3) | 5 | 0.230 | 0.000 | 0.240 |
| [0.3, 0.4) | 3 | 0.337 | 0.000 | 0.183 |
| [0.4, 0.5) | 7 | 0.468 | 0.286 | 0.428 |
| [0.5, 0.6) | 7 | 0.545 | 0.286 | 0.501 |
| [0.6, 0.7) | 7 | 0.639 | 0.714 | 0.691 |
| [0.7, 0.8) | 8 | 0.746 | 0.625 | 0.726 |
| [0.8, 0.9) | 13 | 0.848 | 0.923 | 0.749 |
| [0.9, 1.0] | 185 | 0.998 | 1.000 | 0.996 |

ECE 0.0290.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 53 | 21.78 | 223.73 |
| [0.1, 0.2) | 4 | 2.79 | 3.58 |
| [0.2, 0.3) | 6 | 1.75 | 4.17 |
| [0.3, 0.4) | 8 | 1.70 | 2.51 |
| [0.4, 0.5) | 6 | 1.32 | 1.97 |
| [0.5, 0.6) | 4 | 0.98 | 1.26 |
| [0.6, 0.7) | 9 | 1.47 | 1.77 |
| [0.7, 0.8) | 8 | 0.50 | 1.44 |
| [0.8, 0.9) | 8 | 0.87 | 1.19 |
| [0.9, 1.0) | 186 | 0.24 | 0.48 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 185 | 0.137 | 0.329 | 0.996 |
| PARTIAL | 54 | 0.698 | 2.136 | 0.585 |
| HIDDEN | 61 | 21.281 | 154.461 | 0.002 |

Claims at T_range 0.9: n 185 (by regime [182, 3, 0]), precision at 10 mm **1.0000**, false 0 (by regime [0, 0, 0]), recall on CLEAR 0.984; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 1.49 / 4.34 mm.

Gates: |gap| < 0.1 on 2 judged bins -> **PASS** (worst 0.004); PARTIAL bearing median 0.698 deg (n 54) < 2.0 -> **PASS**.

## Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_test_lt1m | 403 | [257, 52, 94] | 253 | 0.9960 | [1, 0, 0] | 0.984 | 1.21 / 2.93 | 0.518 / 1.863 | 0.001 | 0.0000 | 0.0348 | 0.038 | PASS | PASS |
| K3 | 300 | [230, 62, 8] | 217 | 0.9770 | [4, 1, 0] | 0.883 | 2.87 / 9.19 | 1.107 / 9.076 | 0.001 | 0.0000 | 0.0502 | 0.135 | FAIL | PASS |
| K6 | 300 | [186, 93, 21] | 120 | 0.9750 | [2, 1, 0] | 0.586 | 3.84 / 12.93 | 1.104 / 7.500 | 0.002 | 0.0000 | 0.0641 | 0.102 | FAIL | PASS |
| K10 | 300 | [134, 131, 35] | 39 | 1.0000 | [0, 0, 0] | 0.276 | 4.69 / 16.99 | 1.254 / 8.852 | 0.001 | 0.0000 | 0.0977 | 0.209 | FAIL | PASS |
| sphere | 300 | [185, 54, 61] | 185 | 1.0000 | [0, 0, 0] | 0.984 | 1.49 / 4.34 | 0.698 / 2.136 | 0.002 | 0.0000 | 0.0290 | 0.004 | PASS | PASS |

## Spot-check (GT white +, student gold +, 6x)

**K3** -> `p3_results/ap0/student/spotcheck/K3`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 50 | CLEAR | 1.00 | 0.36 | 0.9 | 0.997 | 0.08 | 0.1 | CLAIMED | CLEAR_frame0050_vf1.00_c1.00_CLAIMED.png |
| 286 | CLEAR | 1.00 | 0.78 | 8.7 | 0.972 | 0.63 | 0.9 | CLAIMED | CLEAR_frame0286_vf1.00_c0.97_CLAIMED.png |
| 142 | CLEAR | 0.95 | 1.06 | 12.1 | 0.783 | 0.65 | 1.8 | WITHHELD | CLEAR_frame0142_vf0.95_c0.78_WITHHELD.png |
| 215 | CLEAR | 1.00 | 0.73 | 3.0 | 0.987 | 0.23 | 0.7 | CLAIMED | CLEAR_frame0215_vf1.00_c0.99_CLAIMED.png |
| 137 | PARTIAL | 0.83 | 0.78 | 11.8 | 0.892 | 0.85 | 1.4 | WITHHELD | PARTIAL_frame0137_vf0.83_c0.89_WITHHELD.png |
| 49 | PARTIAL | 0.45 | 0.50 | 104.5 | 0.552 | 2.65 | 4.0 | WITHHELD | PARTIAL_frame0049_vf0.45_c0.55_WITHHELD.png |
| 17 | PARTIAL | 0.83 | 0.51 | 13.6 | 0.755 | 1.45 | 2.2 | WITHHELD | PARTIAL_frame0017_vf0.83_c0.76_WITHHELD.png |
| 64 | PARTIAL | 0.38 | 0.85 | 132.4 | 0.001 | 6.63 | 12.0 | WITHHELD NO-TARGET | PARTIAL_frame0064_vf0.38_c0.00_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 422.7 | 0.004 | 9.94 | 15.0 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 227 | HIDDEN | 0.00 | 0.34 | 2888.6 | 0.000 | 7.42 | 13.4 | WITHHELD NO-TARGET | HIDDEN_frame0227_vf0.00_c0.00_WITHHELD.png |
| 216 | HIDDEN | 0.00 | 0.42 | 376.6 | 0.000 | 18.86 | 41.7 | WITHHELD NO-TARGET | HIDDEN_frame0216_vf0.00_c0.00_WITHHELD.png |
| 22 | HIDDEN | 0.05 | 0.49 | 84.3 | 0.000 | 2.71 | 4.0 | WITHHELD NO-TARGET | HIDDEN_frame0022_vf0.05_c0.00_WITHHELD.png |

**K6** -> `p3_results/ap0/student/spotcheck/K6`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 118 | CLEAR | 1.00 | 1.04 | 6.5 | 0.924 | 0.31 | 0.7 | CLAIMED | CLEAR_frame0118_vf1.00_c0.92_CLAIMED.png |
| 61 | CLEAR | 1.00 | 0.80 | 4.0 | 0.806 | 0.28 | 0.4 | WITHHELD | CLEAR_frame0061_vf1.00_c0.81_WITHHELD.png |
| 125 | CLEAR | 1.00 | 0.32 | 2.1 | 0.928 | 0.37 | 0.6 | CLAIMED | CLEAR_frame0125_vf1.00_c0.93_CLAIMED.png |
| 257 | CLEAR | 0.99 | 0.29 | 2.0 | 0.995 | 0.30 | 0.5 | CLAIMED | CLEAR_frame0257_vf0.99_c1.00_CLAIMED.png |
| 14 | PARTIAL | 0.61 | 0.32 | 8.8 | 0.720 | 1.54 | 2.5 | WITHHELD | PARTIAL_frame0014_vf0.61_c0.72_WITHHELD.png |
| 178 | PARTIAL | 0.29 | 0.92 | 112.5 | 0.167 | 6.97 | 14.2 | WITHHELD | PARTIAL_frame0178_vf0.29_c0.17_WITHHELD.png |
| 189 | PARTIAL | 0.67 | 1.07 | 27.0 | 0.691 | 0.28 | 0.8 | WITHHELD | PARTIAL_frame0189_vf0.67_c0.69_WITHHELD.png |
| 273 | PARTIAL | 0.67 | 0.59 | 6.7 | 0.758 | 0.65 | 1.3 | WITHHELD | PARTIAL_frame0273_vf0.67_c0.76_WITHHELD.png |
| 294 | HIDDEN | 0.00 | 0.49 | 142.3 | 0.001 | 3.23 | 4.9 | WITHHELD NO-TARGET | HIDDEN_frame0294_vf0.00_c0.00_WITHHELD.png |
| 267 | HIDDEN | 0.00 | 0.66 | 239.6 | 0.000 | 17.78 | 39.1 | WITHHELD NO-TARGET | HIDDEN_frame0267_vf0.00_c0.00_WITHHELD.png |
| 121 | HIDDEN | 0.00 | 0.65 | 300.6 | 0.001 | 24.19 | 48.7 | WITHHELD NO-TARGET | HIDDEN_frame0121_vf0.00_c0.00_WITHHELD.png |
| 210 | HIDDEN | 0.07 | 0.81 | 98.6 | 0.001 | 5.13 | 8.5 | WITHHELD NO-TARGET | HIDDEN_frame0210_vf0.07_c0.00_WITHHELD.png |

**K10** -> `p3_results/ap0/student/spotcheck/K10`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 184 | CLEAR | 0.96 | 0.82 | 8.5 | 0.728 | 0.59 | 1.0 | WITHHELD | CLEAR_frame0184_vf0.96_c0.73_WITHHELD.png |
| 284 | CLEAR | 1.00 | 0.54 | 8.4 | 0.616 | 0.88 | 1.4 | WITHHELD | CLEAR_frame0284_vf1.00_c0.62_WITHHELD.png |
| 269 | CLEAR | 1.00 | 0.42 | 0.6 | 0.965 | 0.07 | 0.2 | CLAIMED | CLEAR_frame0269_vf1.00_c0.97_CLAIMED.png |
| 125 | CLEAR | 0.92 | 0.32 | 2.7 | 0.750 | 0.49 | 0.8 | WITHHELD | CLEAR_frame0125_vf0.92_c0.75_WITHHELD.png |
| 183 | PARTIAL | 0.87 | 0.71 | 4.3 | 0.856 | 0.34 | 0.7 | WITHHELD | PARTIAL_frame0183_vf0.87_c0.86_WITHHELD.png |
| 16 | PARTIAL | 0.74 | 0.31 | 7.8 | 0.860 | 1.42 | 2.4 | WITHHELD | PARTIAL_frame0016_vf0.74_c0.86_WITHHELD.png |
| 186 | PARTIAL | 0.86 | 0.42 | 3.1 | 0.789 | 0.42 | 1.2 | WITHHELD | PARTIAL_frame0186_vf0.86_c0.79_WITHHELD.png |
| 278 | PARTIAL | 0.68 | 1.02 | 10.3 | 0.433 | 0.58 | 1.6 | WITHHELD | PARTIAL_frame0278_vf0.68_c0.43_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 82.6 | 0.000 | 6.09 | 9.2 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 99 | HIDDEN | 0.04 | 0.31 | 82.8 | 0.000 | 3.44 | 5.2 | WITHHELD NO-TARGET | HIDDEN_frame0099_vf0.04_c0.00_WITHHELD.png |
| 39 | HIDDEN | 0.00 | 0.51 | 119.4 | 0.001 | 3.65 | 5.5 | WITHHELD NO-TARGET | HIDDEN_frame0039_vf0.00_c0.00_WITHHELD.png |
| 122 | HIDDEN | 0.00 | 0.42 | 428.3 | 0.000 | 38.48 | 75.2 | WITHHELD NO-TARGET | HIDDEN_frame0122_vf0.00_c0.00_WITHHELD.png |

**sphere** -> `p3_results/ap0/student/spotcheck/sphere`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 283 | CLEAR | 1.00 | 0.30 | 1.2 | 1.000 | 0.04 | 0.1 | CLAIMED | CLEAR_frame0283_vf1.00_c1.00_CLAIMED.png |
| 164 | CLEAR | 1.00 | 0.86 | 2.7 | 1.000 | 0.17 | 0.3 | CLAIMED | CLEAR_frame0164_vf1.00_c1.00_CLAIMED.png |
| 116 | CLEAR | 1.00 | 0.80 | 2.6 | 1.000 | 0.18 | 0.3 | CLAIMED | CLEAR_frame0116_vf1.00_c1.00_CLAIMED.png |
| 193 | CLEAR | 1.00 | 1.01 | 1.1 | 1.000 | 0.00 | 0.1 | CLAIMED | CLEAR_frame0193_vf1.00_c1.00_CLAIMED.png |
| 240 | PARTIAL | 0.58 | 0.50 | 248.4 | 0.526 | 0.27 | 0.4 | WITHHELD | PARTIAL_frame0240_vf0.58_c0.53_WITHHELD.png |
| 215 | PARTIAL | 0.63 | 0.72 | 5.8 | 0.656 | 0.47 | 1.2 | WITHHELD | PARTIAL_frame0215_vf0.63_c0.66_WITHHELD.png |
| 92 | PARTIAL | 0.16 | 0.30 | 62.7 | 0.319 | 2.41 | 3.6 | WITHHELD | PARTIAL_frame0092_vf0.16_c0.32_WITHHELD.png |
| 278 | PARTIAL | 0.33 | 0.29 | 96.5 | 0.413 | 0.52 | 0.8 | WITHHELD | PARTIAL_frame0278_vf0.33_c0.41_WITHHELD.png |
| 66 | HIDDEN | 0.00 | 0.79 | 117.4 | 0.002 | 8.17 | 13.2 | WITHHELD NO-TARGET | HIDDEN_frame0066_vf0.00_c0.00_WITHHELD.png |
| 114 | HIDDEN | 0.00 | 1.37 | 1629.5 | 0.000 | 71.33 | 229.7 | WITHHELD NO-TARGET | HIDDEN_frame0114_vf0.00_c0.00_WITHHELD.png |
| 72 | HIDDEN | 0.00 | 0.29 | 173.0 | 0.000 | 4.96 | 7.4 | WITHHELD NO-TARGET | HIDDEN_frame0072_vf0.00_c0.00_WITHHELD.png |
| 226 | HIDDEN | 0.00 | 0.62 | 188.6 | 0.003 | 4.73 | 9.7 | WITHHELD NO-TARGET | HIDDEN_frame0226_vf0.00_c0.00_WITHHELD.png |

Wall-clock 5 s.
