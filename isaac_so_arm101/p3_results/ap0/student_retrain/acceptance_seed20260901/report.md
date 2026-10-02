# AP-0 -- the frozen student under leaves

Student `phaseC_seed20260901_selected.pt`; T_range 0.9, T_none 0.1, correct = 3-D error <= 10.0 mm.

### pilot TEST split, < 1.0 m (the reference calibration; sphere occluder, LD-1-fixed labels) -- n 403 (CLEAR / PARTIAL / HIDDEN [257, 52, 94])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.000 | 0.002 | +0.002 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.170 | 0.212 | +0.042 | 0.000 | 0.000 |
| [0.2, 0.3) | 4 | 0.228 | 0.247 | +0.019 | 0.000 | 0.000 |
| [0.3, 0.4) | 6 | 0.372 | 0.423 | +0.051 | 0.000 | 0.000 |
| [0.4, 0.5) | 7 | 0.442 | 0.465 | +0.023 | 0.143 | 0.000 |
| [0.5, 0.6) | 10 | 0.550 | 0.663 | +0.113 | 0.100 | 0.600 |
| [0.6, 0.7) | 8 | 0.646 | 0.791 | +0.145 | 0.250 | 0.625 |
| [0.7, 0.8) | 7 | 0.740 | 0.837 | +0.096 | 0.286 | 0.714 |
| [0.8, 0.9) | 6 | 0.846 | 0.841 | -0.005 | 0.333 | 1.000 |
| [0.9, 1.0] | 257 | 0.999 | 0.998 | -0.001 | 0.992 | 0.996 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 95 | 0.003 | 0.000 | 0.002 |
| [0.1, 0.2) | 2 | 0.177 | 0.000 | 0.184 |
| [0.2, 0.3) | 7 | 0.251 | 0.000 | 0.329 |
| [0.3, 0.4) | 3 | 0.340 | 0.000 | 0.271 |
| [0.4, 0.5) | 8 | 0.451 | 0.250 | 0.480 |
| [0.5, 0.6) | 2 | 0.566 | 0.000 | 0.491 |
| [0.6, 0.7) | 4 | 0.644 | 0.500 | 0.552 |
| [0.7, 0.8) | 14 | 0.744 | 0.786 | 0.721 |
| [0.8, 0.9) | 5 | 0.864 | 0.600 | 0.716 |
| [0.9, 1.0] | 263 | 0.999 | 0.989 | 0.990 |

ECE 0.0280.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 84 | 34.32 | 138.83 |
| [0.1, 0.2) | 4 | 2.37 | 4.25 |
| [0.2, 0.3) | 4 | 2.57 | 3.26 |
| [0.3, 0.4) | 6 | 2.28 | 3.21 |
| [0.4, 0.5) | 7 | 1.87 | 3.19 |
| [0.5, 0.6) | 10 | 1.33 | 2.34 |
| [0.6, 0.7) | 8 | 0.92 | 1.87 |
| [0.7, 0.8) | 7 | 0.69 | 1.26 |
| [0.8, 0.9) | 6 | 0.55 | 0.75 |
| [0.9, 1.0) | 257 | 0.34 | 0.74 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 257 | 0.190 | 0.504 | 0.998 |
| PARTIAL | 52 | 0.689 | 2.207 | 0.605 |
| HIDDEN | 94 | 21.139 | 159.074 | 0.002 |

Claims at T_range 0.9: n 263 (by regime [255, 8, 0]), precision at 10 mm **0.9886**, false 3 (by regime [1, 2, 0]), recall on CLEAR 0.992; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 1.74 / 5.83 mm.

Gates: |gap| < 0.05 on 3 judged bins -> **FAIL** (worst 0.113; failing: [0.5,0.6) gap +0.113 n 10); PARTIAL bearing median 0.689 deg (n 52) < 2.0 -> **PASS**.

### sphere (p3_results/ap0/sphere/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [185, 54, 61])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 61 | 0.000 | 0.011 | +0.011 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.160 | 0.168 | +0.009 | 0.000 | 0.000 |
| [0.2, 0.3) | 6 | 0.223 | 0.147 | -0.075 | 0.000 | 0.000 |
| [0.3, 0.4) | 8 | 0.339 | 0.430 | +0.090 | 0.125 | 0.000 |
| [0.4, 0.5) | 6 | 0.445 | 0.464 | +0.019 | 0.000 | 0.000 |
| [0.5, 0.6) | 4 | 0.564 | 0.464 | -0.100 | 0.000 | 0.000 |
| [0.6, 0.7) | 9 | 0.644 | 0.727 | +0.082 | 0.111 | 0.889 |
| [0.7, 0.8) | 8 | 0.739 | 0.823 | +0.084 | 0.250 | 0.875 |
| [0.8, 0.9) | 8 | 0.863 | 0.874 | +0.011 | 0.500 | 0.875 |
| [0.9, 1.0] | 186 | 0.998 | 0.994 | -0.004 | 0.984 | 0.989 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 62 | 0.006 | 0.000 | 0.014 |
| [0.1, 0.2) | 6 | 0.161 | 0.000 | 0.112 |
| [0.2, 0.3) | 5 | 0.251 | 0.000 | 0.273 |
| [0.3, 0.4) | 6 | 0.361 | 0.000 | 0.375 |
| [0.4, 0.5) | 5 | 0.427 | 0.200 | 0.470 |
| [0.5, 0.6) | 6 | 0.550 | 0.167 | 0.561 |
| [0.6, 0.7) | 4 | 0.654 | 1.000 | 0.767 |
| [0.7, 0.8) | 8 | 0.761 | 0.750 | 0.739 |
| [0.8, 0.9) | 7 | 0.853 | 0.857 | 0.745 |
| [0.9, 1.0] | 191 | 0.997 | 0.984 | 0.988 |

ECE 0.0402.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 53 | 39.80 | 195.89 |
| [0.1, 0.2) | 4 | 3.08 | 27.35 |
| [0.2, 0.3) | 6 | 3.92 | 4.68 |
| [0.3, 0.4) | 8 | 1.59 | 4.38 |
| [0.4, 0.5) | 6 | 1.04 | 4.02 |
| [0.5, 0.6) | 4 | 0.61 | 1.71 |
| [0.6, 0.7) | 9 | 0.81 | 2.25 |
| [0.7, 0.8) | 8 | 1.36 | 1.98 |
| [0.8, 0.9) | 8 | 0.79 | 1.20 |
| [0.9, 1.0) | 186 | 0.37 | 0.83 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 185 | 0.202 | 0.499 | 0.996 |
| PARTIAL | 54 | 0.697 | 2.832 | 0.561 |
| HIDDEN | 61 | 26.580 | 165.738 | 0.011 |

Claims at T_range 0.9: n 191 (by regime [183, 8, 0]), precision at 10 mm **0.9843**, false 3 (by regime [2, 1, 0]), recall on CLEAR 0.989; no-target (c_hat < 0.1) on HIDDEN 0.951, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.06 / 6.82 mm.

Gates: |gap| < 0.05 on 2 judged bins -> **PASS** (worst 0.011); PARTIAL bearing median 0.697 deg (n 54) < 2.0 -> **PASS**.

### K3 (p3_results/ap0/leaf_k3/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [230, 62, 8])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 8 | 0.011 | 0.013 | +0.002 | 0.000 | 0.000 |
| [0.1, 0.2) | 1 | 0.162 | 0.032 | -0.131 | 0.000 | 0.000 |
| [0.2, 0.3) | 7 | 0.260 | 0.361 | +0.101 | 0.000 | 0.000 |
| [0.3, 0.4) | 10 | 0.332 | 0.407 | +0.075 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.431 | 0.814 | +0.383 | 0.667 | 0.000 |
| [0.5, 0.6) | 6 | 0.554 | 0.714 | +0.160 | 0.500 | 0.667 |
| [0.6, 0.7) | 10 | 0.646 | 0.833 | +0.187 | 0.300 | 0.400 |
| [0.7, 0.8) | 8 | 0.749 | 0.888 | +0.139 | 0.750 | 0.875 |
| [0.8, 0.9) | 17 | 0.850 | 0.919 | +0.068 | 0.647 | 1.000 |
| [0.9, 1.0] | 230 | 0.995 | 0.995 | +0.000 | 0.996 | 0.974 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 13 | 0.017 | 0.000 | 0.125 |
| [0.1, 0.2) | 0 | - | - | - |
| [0.2, 0.3) | 5 | 0.266 | 0.000 | 0.316 |
| [0.3, 0.4) | 0 | - | - | - |
| [0.4, 0.5) | 4 | 0.452 | 0.000 | 0.402 |
| [0.5, 0.6) | 5 | 0.567 | 0.200 | 0.369 |
| [0.6, 0.7) | 3 | 0.667 | 0.000 | 0.525 |
| [0.7, 0.8) | 7 | 0.739 | 0.429 | 0.656 |
| [0.8, 0.9) | 9 | 0.841 | 0.778 | 0.740 |
| [0.9, 1.0] | 254 | 0.994 | 0.965 | 0.969 |

ECE 0.0579.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 8 | 11.67 | 35.83 |
| [0.1, 0.2) | 1 | 10.09 | 10.09 |
| [0.2, 0.3) | 7 | 3.26 | 6.69 |
| [0.3, 0.4) | 10 | 3.12 | 7.04 |
| [0.4, 0.5) | 3 | 3.28 | 3.41 |
| [0.5, 0.6) | 6 | 1.84 | 4.83 |
| [0.6, 0.7) | 10 | 1.82 | 2.72 |
| [0.7, 0.8) | 8 | 1.12 | 1.79 |
| [0.8, 0.9) | 17 | 0.58 | 1.13 |
| [0.9, 1.0) | 230 | 0.46 | 1.00 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 230 | 0.246 | 0.639 | 0.995 |
| PARTIAL | 62 | 0.922 | 3.711 | 0.716 |
| HIDDEN | 8 | 7.768 | 19.407 | 0.013 |

Claims at T_range 0.9: n 254 (by regime [229, 25, 0]), precision at 10 mm **0.9646**, false 9 (by regime [6, 3, 0]), recall on CLEAR 0.996; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.37 / 8.67 mm.

Gates: |gap| < 0.05 on 4 judged bins -> **FAIL** (worst 0.187; failing: [0.3,0.4) gap +0.075 n 10; [0.6,0.7) gap +0.187 n 10; [0.8,0.9) gap +0.068 n 17); PARTIAL bearing median 0.922 deg (n 62) < 2.0 -> **PASS**.

### K6 (p3_results/ap0/leaf_k6/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [186, 93, 21])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 21 | 0.020 | 0.023 | +0.003 | 0.000 | 0.000 |
| [0.1, 0.2) | 3 | 0.151 | 0.057 | -0.094 | 0.000 | 0.000 |
| [0.2, 0.3) | 9 | 0.263 | 0.295 | +0.032 | 0.000 | 0.000 |
| [0.3, 0.4) | 9 | 0.340 | 0.360 | +0.020 | 0.000 | 0.000 |
| [0.4, 0.5) | 5 | 0.448 | 0.637 | +0.190 | 0.200 | 0.200 |
| [0.5, 0.6) | 12 | 0.559 | 0.735 | +0.177 | 0.250 | 0.500 |
| [0.6, 0.7) | 14 | 0.656 | 0.854 | +0.198 | 0.500 | 0.571 |
| [0.7, 0.8) | 12 | 0.744 | 0.840 | +0.096 | 0.667 | 0.750 |
| [0.8, 0.9) | 28 | 0.862 | 0.905 | +0.043 | 0.643 | 0.857 |
| [0.9, 1.0] | 187 | 0.991 | 0.984 | -0.007 | 0.952 | 0.952 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 28 | 0.030 | 0.000 | 0.079 |
| [0.1, 0.2) | 2 | 0.153 | 0.000 | 0.264 |
| [0.2, 0.3) | 2 | 0.288 | 0.000 | 0.351 |
| [0.3, 0.4) | 6 | 0.356 | 0.000 | 0.312 |
| [0.4, 0.5) | 5 | 0.476 | 0.000 | 0.459 |
| [0.5, 0.6) | 5 | 0.549 | 0.000 | 0.430 |
| [0.6, 0.7) | 10 | 0.665 | 0.600 | 0.669 |
| [0.7, 0.8) | 12 | 0.758 | 0.917 | 0.731 |
| [0.8, 0.9) | 15 | 0.853 | 0.733 | 0.843 |
| [0.9, 1.0] | 215 | 0.988 | 0.921 | 0.953 |

ECE 0.0926.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 21 | 9.15 | 56.67 |
| [0.1, 0.2) | 3 | 8.11 | 14.37 |
| [0.2, 0.3) | 9 | 3.48 | 5.60 |
| [0.3, 0.4) | 9 | 3.14 | 13.35 |
| [0.4, 0.5) | 5 | 1.66 | 3.99 |
| [0.5, 0.6) | 12 | 1.87 | 2.46 |
| [0.6, 0.7) | 14 | 1.64 | 2.26 |
| [0.7, 0.8) | 12 | 1.79 | 2.13 |
| [0.8, 0.9) | 28 | 0.73 | 1.53 |
| [0.9, 1.0) | 187 | 0.60 | 1.14 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 186 | 0.312 | 0.780 | 0.984 |
| PARTIAL | 93 | 0.962 | 3.570 | 0.714 |
| HIDDEN | 21 | 3.773 | 28.366 | 0.023 |

Claims at T_range 0.9: n 215 (by regime [177, 38, 0]), precision at 10 mm **0.9209**, false 17 (by regime [9, 8, 0]), recall on CLEAR 0.952; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.97 / 9.70 mm.

Gates: |gap| < 0.05 on 6 judged bins -> **FAIL** (worst 0.198; failing: [0.5,0.6) gap +0.177 n 12; [0.6,0.7) gap +0.198 n 14; [0.7,0.8) gap +0.096 n 12); PARTIAL bearing median 0.962 deg (n 93) < 2.0 -> **PASS**.

### K10 (p3_results/ap0/leaf_k10/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [134, 131, 35])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 35 | 0.020 | 0.031 | +0.011 | 0.000 | 0.000 |
| [0.1, 0.2) | 7 | 0.146 | 0.134 | -0.011 | 0.000 | 0.000 |
| [0.2, 0.3) | 14 | 0.256 | 0.248 | -0.008 | 0.000 | 0.000 |
| [0.3, 0.4) | 11 | 0.334 | 0.260 | -0.074 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.475 | 0.435 | -0.040 | 0.000 | 0.333 |
| [0.5, 0.6) | 22 | 0.559 | 0.644 | +0.085 | 0.091 | 0.500 |
| [0.6, 0.7) | 22 | 0.655 | 0.759 | +0.103 | 0.182 | 0.591 |
| [0.7, 0.8) | 16 | 0.742 | 0.843 | +0.101 | 0.375 | 0.625 |
| [0.8, 0.9) | 35 | 0.856 | 0.864 | +0.008 | 0.571 | 0.914 |
| [0.9, 1.0] | 135 | 0.983 | 0.962 | -0.021 | 0.904 | 0.926 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 38 | 0.024 | 0.000 | 0.055 |
| [0.1, 0.2) | 13 | 0.150 | 0.000 | 0.196 |
| [0.2, 0.3) | 10 | 0.264 | 0.000 | 0.328 |
| [0.3, 0.4) | 6 | 0.342 | 0.000 | 0.293 |
| [0.4, 0.5) | 7 | 0.468 | 0.286 | 0.448 |
| [0.5, 0.6) | 10 | 0.553 | 0.500 | 0.659 |
| [0.6, 0.7) | 16 | 0.661 | 0.562 | 0.692 |
| [0.7, 0.8) | 24 | 0.755 | 0.667 | 0.756 |
| [0.8, 0.9) | 22 | 0.851 | 0.955 | 0.792 |
| [0.9, 1.0] | 154 | 0.976 | 0.903 | 0.946 |

ECE 0.0889.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 35 | 7.54 | 41.25 |
| [0.1, 0.2) | 7 | 7.42 | 9.63 |
| [0.2, 0.3) | 14 | 3.98 | 6.62 |
| [0.3, 0.4) | 11 | 2.90 | 9.12 |
| [0.4, 0.5) | 3 | 1.57 | 2.60 |
| [0.5, 0.6) | 22 | 1.84 | 2.67 |
| [0.6, 0.7) | 22 | 1.79 | 2.79 |
| [0.7, 0.8) | 16 | 1.46 | 2.34 |
| [0.8, 0.9) | 35 | 0.91 | 1.62 |
| [0.9, 1.0) | 135 | 0.60 | 1.34 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 134 | 0.312 | 0.812 | 0.962 |
| PARTIAL | 131 | 0.936 | 4.030 | 0.642 |
| HIDDEN | 35 | 4.590 | 25.143 | 0.031 |

Claims at T_range 0.9: n 154 (by regime [121, 33, 0]), precision at 10 mm **0.9026**, false 15 (by regime [7, 8, 0]), recall on CLEAR 0.903; no-target (c_hat < 0.1) on HIDDEN 0.886, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.17 / 10.57 mm.

Gates: |gap| < 0.05 on 8 judged bins -> **FAIL** (worst 0.103; failing: [0.3,0.4) gap -0.074 n 11; [0.5,0.6) gap +0.085 n 22; [0.6,0.7) gap +0.103 n 22; [0.7,0.8) gap +0.101 n 16); PARTIAL bearing median 0.936 deg (n 131) < 2.0 -> **PASS**.

## Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_test_lt1m | 403 | [257, 52, 94] | 263 | 0.9886 | [1, 2, 0] | 0.992 | 1.74 / 5.83 | 0.689 / 2.207 | 0.002 | 0.0000 | 0.0280 | 0.113 | FAIL | PASS |
| sphere | 300 | [185, 54, 61] | 191 | 0.9843 | [2, 1, 0] | 0.989 | 2.06 / 6.82 | 0.697 / 2.832 | 0.011 | 0.0000 | 0.0402 | 0.011 | PASS | PASS |
| K3 | 300 | [230, 62, 8] | 254 | 0.9646 | [6, 3, 0] | 0.996 | 2.37 / 8.67 | 0.922 / 3.711 | 0.013 | 0.0000 | 0.0579 | 0.187 | FAIL | PASS |
| K6 | 300 | [186, 93, 21] | 215 | 0.9209 | [9, 8, 0] | 0.952 | 2.97 / 9.70 | 0.962 / 3.570 | 0.023 | 0.0000 | 0.0926 | 0.198 | FAIL | PASS |
| K10 | 300 | [134, 131, 35] | 154 | 0.9026 | [7, 8, 0] | 0.903 | 3.17 / 10.57 | 0.936 / 4.030 | 0.031 | 0.0000 | 0.0889 | 0.103 | FAIL | PASS |

## Spot-check (GT white +, student gold +, 6x)

**sphere** -> `p3_results/ap0/student_retrain/acceptance_seed20260901/spotcheck/sphere`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 283 | CLEAR | 1.00 | 0.30 | 1.2 | 1.000 | 0.12 | 0.2 | CLAIMED | CLEAR_frame0283_vf1.00_c1.00_CLAIMED.png |
| 164 | CLEAR | 1.00 | 0.86 | 2.7 | 1.000 | 0.18 | 0.3 | CLAIMED | CLEAR_frame0164_vf1.00_c1.00_CLAIMED.png |
| 116 | CLEAR | 1.00 | 0.80 | 10.4 | 0.984 | 0.70 | 1.1 | CLAIMED | CLEAR_frame0116_vf1.00_c0.98_CLAIMED.png |
| 193 | CLEAR | 1.00 | 1.01 | 7.8 | 1.000 | 0.44 | 0.9 | CLAIMED | CLEAR_frame0193_vf1.00_c1.00_CLAIMED.png |
| 240 | PARTIAL | 0.58 | 0.50 | 257.7 | 0.318 | 1.42 | 2.2 | WITHHELD | PARTIAL_frame0240_vf0.58_c0.32_WITHHELD.png |
| 215 | PARTIAL | 0.63 | 0.72 | 172.3 | 0.568 | 0.60 | 1.2 | WITHHELD | PARTIAL_frame0215_vf0.63_c0.57_WITHHELD.png |
| 92 | PARTIAL | 0.16 | 0.30 | 71.9 | 0.192 | 1.68 | 2.5 | WITHHELD | PARTIAL_frame0092_vf0.16_c0.19_WITHHELD.png |
| 278 | PARTIAL | 0.33 | 0.29 | 91.2 | 0.360 | 0.86 | 1.3 | WITHHELD | PARTIAL_frame0278_vf0.33_c0.36_WITHHELD.png |
| 66 | HIDDEN | 0.00 | 0.79 | 326.0 | 0.000 | 14.16 | 22.7 | WITHHELD NO-TARGET | HIDDEN_frame0066_vf0.00_c0.00_WITHHELD.png |
| 114 | HIDDEN | 0.00 | 1.37 | 2475.9 | 0.013 | 96.72 | 272.1 | WITHHELD NO-TARGET | HIDDEN_frame0114_vf0.00_c0.01_WITHHELD.png |
| 72 | HIDDEN | 0.00 | 0.29 | 172.6 | 0.002 | 0.72 | 1.1 | WITHHELD NO-TARGET | HIDDEN_frame0072_vf0.00_c0.00_WITHHELD.png |
| 226 | HIDDEN | 0.00 | 0.62 | 564.4 | 0.000 | 23.94 | 42.9 | WITHHELD NO-TARGET | HIDDEN_frame0226_vf0.00_c0.00_WITHHELD.png |

**K3** -> `p3_results/ap0/student_retrain/acceptance_seed20260901/spotcheck/K3`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 50 | CLEAR | 1.00 | 0.36 | 0.9 | 1.000 | 0.10 | 0.2 | CLAIMED | CLEAR_frame0050_vf1.00_c1.00_CLAIMED.png |
| 286 | CLEAR | 1.00 | 0.78 | 3.4 | 1.000 | 0.24 | 0.4 | CLAIMED | CLEAR_frame0286_vf1.00_c1.00_CLAIMED.png |
| 142 | CLEAR | 0.95 | 1.06 | 6.8 | 0.999 | 0.34 | 0.8 | CLAIMED | CLEAR_frame0142_vf0.95_c1.00_CLAIMED.png |
| 215 | CLEAR | 1.00 | 0.73 | 5.8 | 1.000 | 0.45 | 1.0 | CLAIMED | CLEAR_frame0215_vf1.00_c1.00_CLAIMED.png |
| 137 | PARTIAL | 0.83 | 0.78 | 4.7 | 1.000 | 0.32 | 0.5 | CLAIMED | PARTIAL_frame0137_vf0.83_c1.00_CLAIMED.png |
| 49 | PARTIAL | 0.45 | 0.50 | 20.0 | 0.596 | 2.18 | 3.3 | WITHHELD | PARTIAL_frame0049_vf0.45_c0.60_WITHHELD.png |
| 17 | PARTIAL | 0.83 | 0.51 | 6.1 | 0.830 | 0.66 | 1.0 | WITHHELD | PARTIAL_frame0017_vf0.83_c0.83_WITHHELD.png |
| 64 | PARTIAL | 0.38 | 0.85 | 25.3 | 0.247 | 1.57 | 2.8 | WITHHELD | PARTIAL_frame0064_vf0.38_c0.25_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 81.1 | 0.002 | 7.62 | 11.5 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 227 | HIDDEN | 0.00 | 0.34 | 2552.4 | 0.000 | 19.62 | 33.2 | WITHHELD NO-TARGET | HIDDEN_frame0227_vf0.00_c0.00_WITHHELD.png |
| 216 | HIDDEN | 0.00 | 0.42 | 657.6 | 0.000 | 19.00 | 41.9 | WITHHELD NO-TARGET | HIDDEN_frame0216_vf0.00_c0.00_WITHHELD.png |
| 22 | HIDDEN | 0.05 | 0.49 | 72.7 | 0.071 | 7.92 | 11.9 | WITHHELD NO-TARGET | HIDDEN_frame0022_vf0.05_c0.07_WITHHELD.png |

**K6** -> `p3_results/ap0/student_retrain/acceptance_seed20260901/spotcheck/K6`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 118 | CLEAR | 1.00 | 1.04 | 7.7 | 0.998 | 0.40 | 0.9 | CLAIMED | CLEAR_frame0118_vf1.00_c1.00_CLAIMED.png |
| 61 | CLEAR | 1.00 | 0.80 | 4.6 | 0.971 | 0.33 | 0.5 | CLAIMED | CLEAR_frame0061_vf1.00_c0.97_CLAIMED.png |
| 125 | CLEAR | 1.00 | 0.32 | 3.9 | 0.991 | 0.70 | 1.2 | CLAIMED | CLEAR_frame0125_vf1.00_c0.99_CLAIMED.png |
| 257 | CLEAR | 0.99 | 0.29 | 1.3 | 1.000 | 0.05 | 0.1 | CLAIMED | CLEAR_frame0257_vf0.99_c1.00_CLAIMED.png |
| 14 | PARTIAL | 0.61 | 0.32 | 6.8 | 0.773 | 1.20 | 1.9 | WITHHELD | PARTIAL_frame0014_vf0.61_c0.77_WITHHELD.png |
| 178 | PARTIAL | 0.29 | 0.92 | 71.7 | 0.046 | 3.64 | 7.7 | WITHHELD NO-TARGET | PARTIAL_frame0178_vf0.29_c0.05_WITHHELD.png |
| 189 | PARTIAL | 0.67 | 1.07 | 30.6 | 0.991 | 0.39 | 1.0 | CLAIMED | PARTIAL_frame0189_vf0.67_c0.99_CLAIMED.png |
| 273 | PARTIAL | 0.67 | 0.59 | 10.6 | 0.772 | 1.03 | 2.3 | WITHHELD | PARTIAL_frame0273_vf0.67_c0.77_WITHHELD.png |
| 294 | HIDDEN | 0.00 | 0.49 | 100.4 | 0.034 | 3.77 | 5.8 | WITHHELD NO-TARGET | HIDDEN_frame0294_vf0.00_c0.03_WITHHELD.png |
| 267 | HIDDEN | 0.00 | 0.66 | 467.2 | 0.001 | 28.37 | 57.0 | WITHHELD NO-TARGET | HIDDEN_frame0267_vf0.00_c0.00_WITHHELD.png |
| 121 | HIDDEN | 0.00 | 0.65 | 264.1 | 0.034 | 4.01 | 9.4 | WITHHELD NO-TARGET | HIDDEN_frame0121_vf0.00_c0.03_WITHHELD.png |
| 210 | HIDDEN | 0.07 | 0.81 | 106.7 | 0.032 | 0.88 | 1.4 | WITHHELD NO-TARGET | HIDDEN_frame0210_vf0.07_c0.03_WITHHELD.png |

**K10** -> `p3_results/ap0/student_retrain/acceptance_seed20260901/spotcheck/K10`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 184 | CLEAR | 0.96 | 0.82 | 4.7 | 0.822 | 0.33 | 0.6 | WITHHELD | CLEAR_frame0184_vf0.96_c0.82_WITHHELD.png |
| 284 | CLEAR | 1.00 | 0.54 | 1.0 | 0.971 | 0.11 | 0.2 | CLAIMED | CLEAR_frame0284_vf1.00_c0.97_CLAIMED.png |
| 269 | CLEAR | 1.00 | 0.42 | 2.0 | 0.998 | 0.24 | 0.7 | CLAIMED | CLEAR_frame0269_vf1.00_c1.00_CLAIMED.png |
| 125 | CLEAR | 0.92 | 0.32 | 4.3 | 0.882 | 0.76 | 1.3 | WITHHELD | CLEAR_frame0125_vf0.92_c0.88_WITHHELD.png |
| 183 | PARTIAL | 0.87 | 0.71 | 2.9 | 0.951 | 0.23 | 0.6 | CLAIMED | PARTIAL_frame0183_vf0.87_c0.95_CLAIMED.png |
| 16 | PARTIAL | 0.74 | 0.31 | 5.1 | 0.975 | 0.94 | 1.5 | CLAIMED | PARTIAL_frame0016_vf0.74_c0.97_CLAIMED.png |
| 186 | PARTIAL | 0.86 | 0.42 | 1.8 | 0.943 | 0.21 | 0.6 | CLAIMED | PARTIAL_frame0186_vf0.86_c0.94_CLAIMED.png |
| 278 | PARTIAL | 0.68 | 1.02 | 16.5 | 0.986 | 0.92 | 2.2 | CLAIMED | PARTIAL_frame0278_vf0.68_c0.99_CLAIMED.png |
| 296 | HIDDEN | 0.00 | 0.31 | 84.2 | 0.001 | 4.99 | 7.5 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 99 | HIDDEN | 0.04 | 0.31 | 84.6 | 0.001 | 3.90 | 5.9 | WITHHELD NO-TARGET | HIDDEN_frame0099_vf0.04_c0.00_WITHHELD.png |
| 39 | HIDDEN | 0.00 | 0.51 | 130.0 | 0.033 | 2.70 | 4.0 | WITHHELD NO-TARGET | HIDDEN_frame0039_vf0.00_c0.03_WITHHELD.png |
| 122 | HIDDEN | 0.00 | 0.42 | 570.3 | 0.002 | 26.30 | 56.0 | WITHHELD NO-TARGET | HIDDEN_frame0122_vf0.00_c0.00_WITHHELD.png |

Wall-clock 5 s.
