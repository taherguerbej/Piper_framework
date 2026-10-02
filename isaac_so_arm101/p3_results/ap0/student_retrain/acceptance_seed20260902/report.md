# AP-0 -- the frozen student under leaves

Student `phaseC_seed20260902_selected.pt`; T_range 0.9, T_none 0.1, correct = 3-D error <= 10.0 mm.

### pilot TEST split, < 1.0 m (the reference calibration; sphere occluder, LD-1-fixed labels) -- n 403 (CLEAR / PARTIAL / HIDDEN [257, 52, 94])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.000 | 0.009 | +0.008 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.170 | 0.270 | +0.100 | 0.000 | 0.000 |
| [0.2, 0.3) | 4 | 0.228 | 0.239 | +0.011 | 0.000 | 0.000 |
| [0.3, 0.4) | 6 | 0.372 | 0.340 | -0.032 | 0.000 | 0.167 |
| [0.4, 0.5) | 7 | 0.442 | 0.437 | -0.005 | 0.000 | 0.143 |
| [0.5, 0.6) | 10 | 0.550 | 0.605 | +0.055 | 0.100 | 0.300 |
| [0.6, 0.7) | 8 | 0.646 | 0.758 | +0.112 | 0.250 | 0.500 |
| [0.7, 0.8) | 7 | 0.740 | 0.725 | -0.016 | 0.000 | 0.571 |
| [0.8, 0.9) | 6 | 0.846 | 0.878 | +0.032 | 0.500 | 0.833 |
| [0.9, 1.0] | 257 | 0.999 | 0.997 | -0.002 | 0.992 | 0.984 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.008 | 0.000 | 0.003 |
| [0.1, 0.2) | 4 | 0.159 | 0.000 | 0.222 |
| [0.2, 0.3) | 3 | 0.260 | 0.000 | 0.203 |
| [0.3, 0.4) | 8 | 0.339 | 0.000 | 0.355 |
| [0.4, 0.5) | 6 | 0.456 | 0.000 | 0.467 |
| [0.5, 0.6) | 6 | 0.532 | 0.500 | 0.582 |
| [0.6, 0.7) | 6 | 0.640 | 0.500 | 0.528 |
| [0.7, 0.8) | 9 | 0.746 | 0.333 | 0.752 |
| [0.8, 0.9) | 6 | 0.829 | 0.833 | 0.753 |
| [0.9, 1.0] | 261 | 0.997 | 0.985 | 0.994 |

ECE 0.0387.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 84 | 27.61 | 142.27 |
| [0.1, 0.2) | 4 | 2.64 | 3.98 |
| [0.2, 0.3) | 4 | 2.98 | 3.02 |
| [0.3, 0.4) | 6 | 1.34 | 2.91 |
| [0.4, 0.5) | 7 | 1.21 | 3.18 |
| [0.5, 0.6) | 10 | 1.58 | 2.96 |
| [0.6, 0.7) | 8 | 1.32 | 2.32 |
| [0.7, 0.8) | 7 | 0.58 | 1.94 |
| [0.8, 0.9) | 6 | 0.92 | 2.24 |
| [0.9, 1.0) | 257 | 0.40 | 0.90 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 257 | 0.222 | 0.613 | 0.997 |
| PARTIAL | 52 | 0.889 | 1.971 | 0.569 |
| HIDDEN | 94 | 17.628 | 160.077 | 0.009 |

Claims at T_range 0.9: n 261 (by regime [255, 6, 0]), precision at 10 mm **0.9847**, false 4 (by regime [3, 1, 0]), recall on CLEAR 0.992; no-target (c_hat < 0.1) on HIDDEN 0.989, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 1.96 / 6.74 mm.

Gates: |gap| < 0.05 on 3 judged bins -> **FAIL** (worst 0.055; failing: [0.5,0.6) gap +0.055 n 10); PARTIAL bearing median 0.889 deg (n 52) < 2.0 -> **PASS**.

### sphere (p3_results/ap0/sphere/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [185, 54, 61])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 61 | 0.000 | 0.015 | +0.015 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.160 | 0.211 | +0.052 | 0.000 | 0.000 |
| [0.2, 0.3) | 6 | 0.223 | 0.199 | -0.023 | 0.000 | 0.000 |
| [0.3, 0.4) | 8 | 0.339 | 0.464 | +0.124 | 0.000 | 0.000 |
| [0.4, 0.5) | 6 | 0.445 | 0.496 | +0.051 | 0.000 | 0.333 |
| [0.5, 0.6) | 4 | 0.564 | 0.473 | -0.091 | 0.000 | 0.000 |
| [0.6, 0.7) | 9 | 0.644 | 0.691 | +0.047 | 0.111 | 0.667 |
| [0.7, 0.8) | 8 | 0.739 | 0.767 | +0.028 | 0.125 | 0.875 |
| [0.8, 0.9) | 8 | 0.863 | 0.811 | -0.053 | 0.375 | 0.750 |
| [0.9, 1.0] | 186 | 0.998 | 0.990 | -0.008 | 0.973 | 0.978 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 60 | 0.007 | 0.000 | 0.007 |
| [0.1, 0.2) | 3 | 0.121 | 0.000 | 0.151 |
| [0.2, 0.3) | 7 | 0.245 | 0.000 | 0.149 |
| [0.3, 0.4) | 3 | 0.345 | 0.000 | 0.351 |
| [0.4, 0.5) | 8 | 0.432 | 0.125 | 0.417 |
| [0.5, 0.6) | 12 | 0.542 | 0.167 | 0.601 |
| [0.6, 0.7) | 6 | 0.636 | 0.667 | 0.681 |
| [0.7, 0.8) | 6 | 0.744 | 0.667 | 0.693 |
| [0.8, 0.9) | 9 | 0.826 | 0.889 | 0.803 |
| [0.9, 1.0] | 186 | 0.997 | 0.989 | 0.994 |

ECE 0.0434.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 53 | 28.18 | 190.96 |
| [0.1, 0.2) | 4 | 3.78 | 4.82 |
| [0.2, 0.3) | 6 | 4.18 | 11.45 |
| [0.3, 0.4) | 8 | 1.22 | 2.67 |
| [0.4, 0.5) | 6 | 1.82 | 3.22 |
| [0.5, 0.6) | 4 | 1.05 | 1.72 |
| [0.6, 0.7) | 9 | 1.22 | 1.88 |
| [0.7, 0.8) | 8 | 0.84 | 1.73 |
| [0.8, 0.9) | 8 | 0.55 | 1.26 |
| [0.9, 1.0) | 186 | 0.41 | 0.95 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 185 | 0.232 | 0.584 | 0.993 |
| PARTIAL | 54 | 0.773 | 2.810 | 0.555 |
| HIDDEN | 61 | 17.534 | 165.761 | 0.015 |

Claims at T_range 0.9: n 186 (by regime [181, 5, 0]), precision at 10 mm **0.9892**, false 2 (by regime [2, 0, 0]), recall on CLEAR 0.978; no-target (c_hat < 0.1) on HIDDEN 0.951, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.45 / 8.21 mm.

Gates: |gap| < 0.05 on 2 judged bins -> **PASS** (worst 0.015); PARTIAL bearing median 0.773 deg (n 54) < 2.0 -> **PASS**.

### K3 (p3_results/ap0/leaf_k3/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [230, 62, 8])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 8 | 0.011 | 0.024 | +0.013 | 0.000 | 0.000 |
| [0.1, 0.2) | 1 | 0.162 | 0.089 | -0.073 | 0.000 | 0.000 |
| [0.2, 0.3) | 7 | 0.260 | 0.359 | +0.099 | 0.000 | 0.000 |
| [0.3, 0.4) | 10 | 0.332 | 0.379 | +0.047 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.431 | 0.647 | +0.216 | 0.000 | 0.000 |
| [0.5, 0.6) | 6 | 0.554 | 0.643 | +0.089 | 0.000 | 0.500 |
| [0.6, 0.7) | 10 | 0.646 | 0.795 | +0.149 | 0.300 | 0.600 |
| [0.7, 0.8) | 8 | 0.749 | 0.888 | +0.139 | 0.625 | 0.750 |
| [0.8, 0.9) | 17 | 0.850 | 0.887 | +0.037 | 0.529 | 0.941 |
| [0.9, 1.0] | 230 | 0.995 | 0.987 | -0.008 | 0.978 | 0.978 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 12 | 0.037 | 0.000 | 0.111 |
| [0.1, 0.2) | 2 | 0.153 | 0.000 | 0.296 |
| [0.2, 0.3) | 2 | 0.267 | 0.000 | 0.362 |
| [0.3, 0.4) | 4 | 0.336 | 0.000 | 0.271 |
| [0.4, 0.5) | 4 | 0.476 | 0.000 | 0.334 |
| [0.5, 0.6) | 3 | 0.555 | 0.333 | 0.640 |
| [0.6, 0.7) | 7 | 0.653 | 0.143 | 0.462 |
| [0.7, 0.8) | 12 | 0.748 | 0.667 | 0.721 |
| [0.8, 0.9) | 12 | 0.870 | 0.667 | 0.783 |
| [0.9, 1.0] | 242 | 0.989 | 0.983 | 0.981 |

ECE 0.0452.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 8 | 9.35 | 21.14 |
| [0.1, 0.2) | 1 | 4.33 | 4.33 |
| [0.2, 0.3) | 7 | 3.35 | 8.52 |
| [0.3, 0.4) | 10 | 2.77 | 8.26 |
| [0.4, 0.5) | 3 | 1.91 | 2.71 |
| [0.5, 0.6) | 6 | 2.23 | 5.37 |
| [0.6, 0.7) | 10 | 1.56 | 2.26 |
| [0.7, 0.8) | 8 | 1.14 | 1.91 |
| [0.8, 0.9) | 17 | 0.80 | 1.36 |
| [0.9, 1.0) | 230 | 0.53 | 0.99 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 230 | 0.290 | 0.636 | 0.987 |
| PARTIAL | 62 | 0.885 | 3.104 | 0.682 |
| HIDDEN | 8 | 5.461 | 14.400 | 0.024 |

Claims at T_range 0.9: n 242 (by regime [225, 17, 0]), precision at 10 mm **0.9835**, false 4 (by regime [3, 1, 0]), recall on CLEAR 0.978; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.68 / 8.46 mm.

Gates: |gap| < 0.05 on 4 judged bins -> **FAIL** (worst 0.149; failing: [0.6,0.7) gap +0.149 n 10); PARTIAL bearing median 0.885 deg (n 62) < 2.0 -> **PASS**.

### K6 (p3_results/ap0/leaf_k6/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [186, 93, 21])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 21 | 0.020 | 0.039 | +0.019 | 0.000 | 0.000 |
| [0.1, 0.2) | 3 | 0.151 | 0.034 | -0.117 | 0.000 | 0.000 |
| [0.2, 0.3) | 9 | 0.263 | 0.278 | +0.015 | 0.000 | 0.000 |
| [0.3, 0.4) | 9 | 0.340 | 0.316 | -0.024 | 0.000 | 0.111 |
| [0.4, 0.5) | 5 | 0.448 | 0.520 | +0.072 | 0.000 | 0.400 |
| [0.5, 0.6) | 12 | 0.559 | 0.647 | +0.089 | 0.000 | 0.333 |
| [0.6, 0.7) | 14 | 0.656 | 0.778 | +0.122 | 0.286 | 0.643 |
| [0.7, 0.8) | 12 | 0.744 | 0.794 | +0.050 | 0.333 | 0.667 |
| [0.8, 0.9) | 28 | 0.862 | 0.882 | +0.020 | 0.571 | 0.786 |
| [0.9, 1.0] | 187 | 0.991 | 0.976 | -0.015 | 0.930 | 0.963 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 26 | 0.035 | 0.000 | 0.090 |
| [0.1, 0.2) | 4 | 0.125 | 0.000 | 0.099 |
| [0.2, 0.3) | 2 | 0.258 | 0.000 | 0.325 |
| [0.3, 0.4) | 8 | 0.349 | 0.125 | 0.329 |
| [0.4, 0.5) | 5 | 0.434 | 0.000 | 0.451 |
| [0.5, 0.6) | 10 | 0.550 | 0.300 | 0.587 |
| [0.6, 0.7) | 8 | 0.672 | 0.750 | 0.693 |
| [0.7, 0.8) | 15 | 0.754 | 0.800 | 0.708 |
| [0.8, 0.9) | 24 | 0.860 | 0.833 | 0.843 |
| [0.9, 1.0] | 198 | 0.982 | 0.929 | 0.971 |

ECE 0.0696.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 21 | 8.43 | 30.41 |
| [0.1, 0.2) | 3 | 6.46 | 13.24 |
| [0.2, 0.3) | 9 | 3.30 | 9.68 |
| [0.3, 0.4) | 9 | 3.66 | 10.26 |
| [0.4, 0.5) | 5 | 1.83 | 3.01 |
| [0.5, 0.6) | 12 | 1.86 | 2.45 |
| [0.6, 0.7) | 14 | 1.58 | 2.12 |
| [0.7, 0.8) | 12 | 1.28 | 2.15 |
| [0.8, 0.9) | 28 | 0.74 | 1.63 |
| [0.9, 1.0) | 187 | 0.59 | 1.14 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 186 | 0.323 | 0.703 | 0.976 |
| PARTIAL | 93 | 0.837 | 3.272 | 0.664 |
| HIDDEN | 21 | 5.145 | 17.667 | 0.039 |

Claims at T_range 0.9: n 198 (by regime [174, 24, 0]), precision at 10 mm **0.9293**, false 14 (by regime [6, 8, 0]), recall on CLEAR 0.935; no-target (c_hat < 0.1) on HIDDEN 0.857, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.07 / 9.59 mm.

Gates: |gap| < 0.05 on 6 judged bins -> **FAIL** (worst 0.122; failing: [0.5,0.6) gap +0.089 n 12; [0.6,0.7) gap +0.122 n 14); PARTIAL bearing median 0.837 deg (n 93) < 2.0 -> **PASS**.

### K10 (p3_results/ap0/leaf_k10/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [134, 131, 35])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 35 | 0.020 | 0.038 | +0.018 | 0.000 | 0.000 |
| [0.1, 0.2) | 7 | 0.146 | 0.115 | -0.030 | 0.000 | 0.000 |
| [0.2, 0.3) | 14 | 0.256 | 0.242 | -0.013 | 0.000 | 0.000 |
| [0.3, 0.4) | 11 | 0.334 | 0.276 | -0.058 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.475 | 0.494 | +0.019 | 0.000 | 0.333 |
| [0.5, 0.6) | 22 | 0.559 | 0.566 | +0.008 | 0.000 | 0.364 |
| [0.6, 0.7) | 22 | 0.655 | 0.706 | +0.051 | 0.045 | 0.500 |
| [0.7, 0.8) | 16 | 0.742 | 0.783 | +0.041 | 0.188 | 0.625 |
| [0.8, 0.9) | 35 | 0.856 | 0.844 | -0.012 | 0.429 | 0.886 |
| [0.9, 1.0] | 135 | 0.983 | 0.956 | -0.027 | 0.852 | 0.956 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 41 | 0.031 | 0.000 | 0.074 |
| [0.1, 0.2) | 9 | 0.150 | 0.000 | 0.167 |
| [0.2, 0.3) | 7 | 0.259 | 0.000 | 0.239 |
| [0.3, 0.4) | 10 | 0.348 | 0.000 | 0.340 |
| [0.4, 0.5) | 11 | 0.461 | 0.273 | 0.602 |
| [0.5, 0.6) | 14 | 0.554 | 0.214 | 0.598 |
| [0.6, 0.7) | 18 | 0.658 | 0.611 | 0.670 |
| [0.7, 0.8) | 15 | 0.753 | 0.667 | 0.707 |
| [0.8, 0.9) | 41 | 0.852 | 0.902 | 0.856 |
| [0.9, 1.0] | 134 | 0.973 | 0.940 | 0.965 |

ECE 0.0777.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 35 | 11.42 | 34.69 |
| [0.1, 0.2) | 7 | 4.72 | 11.61 |
| [0.2, 0.3) | 14 | 3.63 | 6.14 |
| [0.3, 0.4) | 11 | 3.13 | 9.17 |
| [0.4, 0.5) | 3 | 2.54 | 2.74 |
| [0.5, 0.6) | 22 | 2.18 | 2.85 |
| [0.6, 0.7) | 22 | 2.05 | 3.09 |
| [0.7, 0.8) | 16 | 1.33 | 2.11 |
| [0.8, 0.9) | 35 | 0.82 | 1.92 |
| [0.9, 1.0) | 135 | 0.63 | 1.18 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 134 | 0.336 | 0.731 | 0.957 |
| PARTIAL | 131 | 0.929 | 3.279 | 0.607 |
| HIDDEN | 35 | 6.906 | 17.859 | 0.038 |

Claims at T_range 0.9: n 134 (by regime [115, 19, 0]), precision at 10 mm **0.9403**, false 8 (by regime [6, 2, 0]), recall on CLEAR 0.858; no-target (c_hat < 0.1) on HIDDEN 0.914, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.16 / 9.34 mm.

Gates: |gap| < 0.05 on 8 judged bins -> **FAIL** (worst 0.058; failing: [0.3,0.4) gap -0.058 n 11; [0.6,0.7) gap +0.051 n 22); PARTIAL bearing median 0.929 deg (n 131) < 2.0 -> **PASS**.

## Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_test_lt1m | 403 | [257, 52, 94] | 261 | 0.9847 | [3, 1, 0] | 0.992 | 1.96 / 6.74 | 0.889 / 1.971 | 0.009 | 0.0000 | 0.0387 | 0.055 | FAIL | PASS |
| sphere | 300 | [185, 54, 61] | 186 | 0.9892 | [2, 0, 0] | 0.978 | 2.45 / 8.21 | 0.773 / 2.810 | 0.015 | 0.0000 | 0.0434 | 0.015 | PASS | PASS |
| K3 | 300 | [230, 62, 8] | 242 | 0.9835 | [3, 1, 0] | 0.978 | 2.68 / 8.46 | 0.885 / 3.104 | 0.024 | 0.0000 | 0.0452 | 0.149 | FAIL | PASS |
| K6 | 300 | [186, 93, 21] | 198 | 0.9293 | [6, 8, 0] | 0.935 | 3.07 / 9.59 | 0.837 / 3.272 | 0.039 | 0.0000 | 0.0696 | 0.122 | FAIL | PASS |
| K10 | 300 | [134, 131, 35] | 134 | 0.9403 | [6, 2, 0] | 0.858 | 3.16 / 9.34 | 0.929 / 3.279 | 0.038 | 0.0000 | 0.0777 | 0.058 | FAIL | PASS |

## Spot-check (GT white +, student gold +, 6x)

**sphere** -> `p3_results/ap0/student_retrain/acceptance_seed20260902/spotcheck/sphere`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 283 | CLEAR | 1.00 | 0.30 | 1.2 | 1.000 | 0.07 | 0.1 | CLAIMED | CLEAR_frame0283_vf1.00_c1.00_CLAIMED.png |
| 164 | CLEAR | 1.00 | 0.86 | 3.5 | 1.000 | 0.22 | 0.4 | CLAIMED | CLEAR_frame0164_vf1.00_c1.00_CLAIMED.png |
| 116 | CLEAR | 1.00 | 0.80 | 1.8 | 1.000 | 0.12 | 0.2 | CLAIMED | CLEAR_frame0116_vf1.00_c1.00_CLAIMED.png |
| 193 | CLEAR | 1.00 | 1.01 | 5.5 | 0.997 | 0.31 | 0.7 | CLAIMED | CLEAR_frame0193_vf1.00_c1.00_CLAIMED.png |
| 240 | PARTIAL | 0.58 | 0.50 | 224.0 | 0.391 | 0.35 | 0.5 | WITHHELD | PARTIAL_frame0240_vf0.58_c0.39_WITHHELD.png |
| 215 | PARTIAL | 0.63 | 0.72 | 5.9 | 0.668 | 0.47 | 1.3 | WITHHELD | PARTIAL_frame0215_vf0.63_c0.67_WITHHELD.png |
| 92 | PARTIAL | 0.16 | 0.30 | 74.2 | 0.250 | 0.20 | 0.3 | WITHHELD | PARTIAL_frame0092_vf0.16_c0.25_WITHHELD.png |
| 278 | PARTIAL | 0.33 | 0.29 | 90.8 | 0.418 | 0.89 | 1.3 | WITHHELD | PARTIAL_frame0278_vf0.33_c0.42_WITHHELD.png |
| 66 | HIDDEN | 0.00 | 0.79 | 265.2 | 0.006 | 5.24 | 8.7 | WITHHELD NO-TARGET | HIDDEN_frame0066_vf0.00_c0.01_WITHHELD.png |
| 114 | HIDDEN | 0.00 | 1.37 | 1768.7 | 0.001 | 78.04 | 239.8 | WITHHELD NO-TARGET | HIDDEN_frame0114_vf0.00_c0.00_WITHHELD.png |
| 72 | HIDDEN | 0.00 | 0.29 | 172.4 | 0.031 | 4.62 | 6.9 | WITHHELD NO-TARGET | HIDDEN_frame0072_vf0.00_c0.03_WITHHELD.png |
| 226 | HIDDEN | 0.00 | 0.62 | 393.2 | 0.002 | 16.27 | 30.6 | WITHHELD NO-TARGET | HIDDEN_frame0226_vf0.00_c0.00_WITHHELD.png |

**K3** -> `p3_results/ap0/student_retrain/acceptance_seed20260902/spotcheck/K3`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 50 | CLEAR | 1.00 | 0.36 | 1.0 | 1.000 | 0.07 | 0.1 | CLAIMED | CLEAR_frame0050_vf1.00_c1.00_CLAIMED.png |
| 286 | CLEAR | 1.00 | 0.78 | 2.2 | 0.993 | 0.15 | 0.2 | CLAIMED | CLEAR_frame0286_vf1.00_c0.99_CLAIMED.png |
| 142 | CLEAR | 0.95 | 1.06 | 6.4 | 1.000 | 0.31 | 0.7 | CLAIMED | CLEAR_frame0142_vf0.95_c1.00_CLAIMED.png |
| 215 | CLEAR | 1.00 | 0.73 | 6.0 | 0.999 | 0.47 | 1.3 | CLAIMED | CLEAR_frame0215_vf1.00_c1.00_CLAIMED.png |
| 137 | PARTIAL | 0.83 | 0.78 | 37.0 | 0.998 | 0.71 | 1.1 | CLAIMED | PARTIAL_frame0137_vf0.83_c1.00_CLAIMED.png |
| 49 | PARTIAL | 0.45 | 0.50 | 17.6 | 0.482 | 1.92 | 2.9 | WITHHELD | PARTIAL_frame0049_vf0.45_c0.48_WITHHELD.png |
| 17 | PARTIAL | 0.83 | 0.51 | 5.2 | 0.803 | 0.55 | 0.8 | WITHHELD | PARTIAL_frame0017_vf0.83_c0.80_WITHHELD.png |
| 64 | PARTIAL | 0.38 | 0.85 | 25.1 | 0.272 | 1.62 | 2.8 | WITHHELD | PARTIAL_frame0064_vf0.38_c0.27_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 103.8 | 0.003 | 7.20 | 10.9 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 227 | HIDDEN | 0.00 | 0.34 | 3118.5 | 0.004 | 10.49 | 18.7 | WITHHELD NO-TARGET | HIDDEN_frame0227_vf0.00_c0.00_WITHHELD.png |
| 216 | HIDDEN | 0.00 | 0.42 | 91.9 | 0.011 | 3.68 | 8.3 | WITHHELD NO-TARGET | HIDDEN_frame0216_vf0.00_c0.01_WITHHELD.png |
| 22 | HIDDEN | 0.05 | 0.49 | 98.8 | 0.076 | 5.18 | 7.7 | WITHHELD NO-TARGET | HIDDEN_frame0022_vf0.05_c0.08_WITHHELD.png |

**K6** -> `p3_results/ap0/student_retrain/acceptance_seed20260902/spotcheck/K6`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 118 | CLEAR | 1.00 | 1.04 | 3.3 | 0.998 | 0.15 | 0.4 | CLAIMED | CLEAR_frame0118_vf1.00_c1.00_CLAIMED.png |
| 61 | CLEAR | 1.00 | 0.80 | 7.7 | 0.866 | 0.54 | 0.9 | WITHHELD | CLEAR_frame0061_vf1.00_c0.87_WITHHELD.png |
| 125 | CLEAR | 1.00 | 0.32 | 2.8 | 0.981 | 0.51 | 0.8 | CLAIMED | CLEAR_frame0125_vf1.00_c0.98_CLAIMED.png |
| 257 | CLEAR | 0.99 | 0.29 | 3.5 | 1.000 | 0.62 | 0.9 | CLAIMED | CLEAR_frame0257_vf0.99_c1.00_CLAIMED.png |
| 14 | PARTIAL | 0.61 | 0.32 | 5.9 | 0.691 | 1.04 | 1.7 | WITHHELD | PARTIAL_frame0014_vf0.61_c0.69_WITHHELD.png |
| 178 | PARTIAL | 0.29 | 0.92 | 158.3 | 0.082 | 9.33 | 18.3 | WITHHELD NO-TARGET | PARTIAL_frame0178_vf0.29_c0.08_WITHHELD.png |
| 189 | PARTIAL | 0.67 | 1.07 | 7.1 | 0.775 | 0.35 | 1.0 | WITHHELD | PARTIAL_frame0189_vf0.67_c0.77_WITHHELD.png |
| 273 | PARTIAL | 0.67 | 0.59 | 5.1 | 0.785 | 0.49 | 1.1 | WITHHELD | PARTIAL_frame0273_vf0.67_c0.79_WITHHELD.png |
| 294 | HIDDEN | 0.00 | 0.49 | 90.2 | 0.046 | 4.07 | 6.3 | WITHHELD NO-TARGET | HIDDEN_frame0294_vf0.00_c0.05_WITHHELD.png |
| 267 | HIDDEN | 0.00 | 0.66 | 378.9 | 0.005 | 8.53 | 20.7 | WITHHELD NO-TARGET | HIDDEN_frame0267_vf0.00_c0.01_WITHHELD.png |
| 121 | HIDDEN | 0.00 | 0.65 | 132.6 | 0.046 | 7.79 | 18.4 | WITHHELD NO-TARGET | HIDDEN_frame0121_vf0.00_c0.05_WITHHELD.png |
| 210 | HIDDEN | 0.07 | 0.81 | 108.6 | 0.160 | 1.82 | 2.9 | WITHHELD | HIDDEN_frame0210_vf0.07_c0.16_WITHHELD.png |

**K10** -> `p3_results/ap0/student_retrain/acceptance_seed20260902/spotcheck/K10`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 184 | CLEAR | 0.96 | 0.82 | 9.3 | 0.834 | 0.65 | 1.1 | WITHHELD | CLEAR_frame0184_vf0.96_c0.83_WITHHELD.png |
| 284 | CLEAR | 1.00 | 0.54 | 5.3 | 0.995 | 0.56 | 0.9 | CLAIMED | CLEAR_frame0284_vf1.00_c0.99_CLAIMED.png |
| 269 | CLEAR | 1.00 | 0.42 | 2.8 | 0.989 | 0.38 | 1.0 | CLAIMED | CLEAR_frame0269_vf1.00_c0.99_CLAIMED.png |
| 125 | CLEAR | 0.92 | 0.32 | 3.6 | 0.892 | 0.64 | 1.1 | WITHHELD | CLEAR_frame0125_vf0.92_c0.89_WITHHELD.png |
| 183 | PARTIAL | 0.87 | 0.71 | 4.1 | 0.999 | 0.33 | 1.0 | CLAIMED | PARTIAL_frame0183_vf0.87_c1.00_CLAIMED.png |
| 16 | PARTIAL | 0.74 | 0.31 | 3.2 | 0.857 | 0.60 | 1.0 | WITHHELD | PARTIAL_frame0016_vf0.74_c0.86_WITHHELD.png |
| 186 | PARTIAL | 0.86 | 0.42 | 1.2 | 0.963 | 0.15 | 0.4 | CLAIMED | PARTIAL_frame0186_vf0.86_c0.96_CLAIMED.png |
| 278 | PARTIAL | 0.68 | 1.02 | 17.4 | 0.872 | 0.88 | 2.3 | WITHHELD | PARTIAL_frame0278_vf0.68_c0.87_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 105.9 | 0.008 | 6.99 | 10.6 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.01_WITHHELD.png |
| 99 | HIDDEN | 0.04 | 0.31 | 81.2 | 0.018 | 2.28 | 3.4 | WITHHELD NO-TARGET | HIDDEN_frame0099_vf0.04_c0.02_WITHHELD.png |
| 39 | HIDDEN | 0.00 | 0.51 | 108.1 | 0.010 | 3.42 | 5.1 | WITHHELD NO-TARGET | HIDDEN_frame0039_vf0.00_c0.01_WITHHELD.png |
| 122 | HIDDEN | 0.00 | 0.42 | 514.7 | 0.011 | 22.28 | 49.2 | WITHHELD NO-TARGET | HIDDEN_frame0122_vf0.00_c0.01_WITHHELD.png |

Wall-clock 5 s.
