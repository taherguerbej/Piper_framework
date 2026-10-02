# AP-0 -- the frozen student under leaves

Student `phaseC_seed20260903_selected.pt`; T_range 0.9, T_none 0.1, correct = 3-D error <= 10.0 mm.

### pilot TEST split, < 1.0 m (the reference calibration; sphere occluder, LD-1-fixed labels) -- n 403 (CLEAR / PARTIAL / HIDDEN [257, 52, 94])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.000 | 0.004 | +0.004 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.170 | 0.187 | +0.017 | 0.000 | 0.000 |
| [0.2, 0.3) | 4 | 0.228 | 0.224 | -0.004 | 0.000 | 0.000 |
| [0.3, 0.4) | 6 | 0.372 | 0.323 | -0.049 | 0.000 | 0.000 |
| [0.4, 0.5) | 7 | 0.442 | 0.397 | -0.044 | 0.000 | 0.000 |
| [0.5, 0.6) | 10 | 0.550 | 0.571 | +0.021 | 0.000 | 0.500 |
| [0.6, 0.7) | 8 | 0.646 | 0.659 | +0.013 | 0.000 | 0.375 |
| [0.7, 0.8) | 7 | 0.740 | 0.704 | -0.036 | 0.000 | 0.857 |
| [0.8, 0.9) | 6 | 0.846 | 0.843 | -0.003 | 0.500 | 1.000 |
| [0.9, 1.0] | 257 | 0.999 | 0.997 | -0.002 | 0.992 | 0.996 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 94 | 0.003 | 0.000 | 0.002 |
| [0.1, 0.2) | 4 | 0.139 | 0.000 | 0.144 |
| [0.2, 0.3) | 6 | 0.243 | 0.000 | 0.337 |
| [0.3, 0.4) | 7 | 0.332 | 0.000 | 0.394 |
| [0.4, 0.5) | 6 | 0.456 | 0.167 | 0.437 |
| [0.5, 0.6) | 9 | 0.551 | 0.333 | 0.624 |
| [0.6, 0.7) | 8 | 0.638 | 0.625 | 0.696 |
| [0.7, 0.8) | 6 | 0.747 | 0.833 | 0.675 |
| [0.8, 0.9) | 5 | 0.858 | 1.000 | 0.771 |
| [0.9, 1.0] | 258 | 0.999 | 0.996 | 0.998 |

ECE 0.0260.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 84 | 42.34 | 123.93 |
| [0.1, 0.2) | 4 | 2.64 | 4.30 |
| [0.2, 0.3) | 4 | 3.15 | 4.45 |
| [0.3, 0.4) | 6 | 2.66 | 5.23 |
| [0.4, 0.5) | 7 | 1.76 | 2.60 |
| [0.5, 0.6) | 10 | 2.10 | 2.70 |
| [0.6, 0.7) | 8 | 1.37 | 2.16 |
| [0.7, 0.8) | 7 | 0.75 | 1.29 |
| [0.8, 0.9) | 6 | 1.20 | 1.59 |
| [0.9, 1.0) | 257 | 0.48 | 0.87 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 257 | 0.258 | 0.555 | 0.997 |
| PARTIAL | 52 | 0.914 | 2.288 | 0.526 |
| HIDDEN | 94 | 26.710 | 161.946 | 0.004 |

Claims at T_range 0.9: n 258 (by regime [255, 3, 0]), precision at 10 mm **0.9961**, false 1 (by regime [1, 0, 0]), recall on CLEAR 0.992; no-target (c_hat < 0.1) on HIDDEN 0.989, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.10 / 6.59 mm.

Gates: |gap| < 0.05 on 3 judged bins -> **PASS** (worst 0.021); PARTIAL bearing median 0.914 deg (n 52) < 2.0 -> **PASS**.

### sphere (p3_results/ap0/sphere/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [185, 54, 61])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 61 | 0.000 | 0.004 | +0.004 | 0.000 | 0.000 |
| [0.1, 0.2) | 4 | 0.160 | 0.164 | +0.004 | 0.000 | 0.000 |
| [0.2, 0.3) | 6 | 0.223 | 0.163 | -0.060 | 0.000 | 0.000 |
| [0.3, 0.4) | 8 | 0.339 | 0.410 | +0.071 | 0.000 | 0.000 |
| [0.4, 0.5) | 6 | 0.445 | 0.441 | -0.004 | 0.000 | 0.500 |
| [0.5, 0.6) | 4 | 0.564 | 0.448 | -0.116 | 0.000 | 0.250 |
| [0.6, 0.7) | 9 | 0.644 | 0.687 | +0.043 | 0.111 | 0.889 |
| [0.7, 0.8) | 8 | 0.739 | 0.705 | -0.033 | 0.000 | 1.000 |
| [0.8, 0.9) | 8 | 0.863 | 0.831 | -0.032 | 0.375 | 1.000 |
| [0.9, 1.0] | 186 | 0.998 | 0.992 | -0.005 | 0.978 | 0.989 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 65 | 0.007 | 0.000 | 0.013 |
| [0.1, 0.2) | 2 | 0.170 | 0.000 | 0.189 |
| [0.2, 0.3) | 5 | 0.253 | 0.000 | 0.229 |
| [0.3, 0.4) | 8 | 0.352 | 0.250 | 0.399 |
| [0.4, 0.5) | 6 | 0.448 | 0.667 | 0.558 |
| [0.5, 0.6) | 8 | 0.544 | 0.625 | 0.642 |
| [0.6, 0.7) | 7 | 0.645 | 0.714 | 0.741 |
| [0.7, 0.8) | 5 | 0.746 | 0.800 | 0.648 |
| [0.8, 0.9) | 8 | 0.855 | 0.875 | 0.771 |
| [0.9, 1.0] | 186 | 0.998 | 0.995 | 0.995 |

ECE 0.0214.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 53 | 40.78 | 216.48 |
| [0.1, 0.2) | 4 | 2.59 | 5.39 |
| [0.2, 0.3) | 6 | 3.67 | 10.76 |
| [0.3, 0.4) | 8 | 1.54 | 2.40 |
| [0.4, 0.5) | 6 | 2.40 | 2.89 |
| [0.5, 0.6) | 4 | 0.95 | 1.63 |
| [0.6, 0.7) | 9 | 1.14 | 2.40 |
| [0.7, 0.8) | 8 | 0.86 | 1.20 |
| [0.8, 0.9) | 8 | 0.63 | 0.88 |
| [0.9, 1.0) | 186 | 0.40 | 0.89 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 185 | 0.227 | 0.548 | 0.995 |
| PARTIAL | 54 | 0.750 | 3.099 | 0.525 |
| HIDDEN | 61 | 29.308 | 149.494 | 0.004 |

Claims at T_range 0.9: n 186 (by regime [182, 4, 0]), precision at 10 mm **0.9946**, false 1 (by regime [1, 0, 0]), recall on CLEAR 0.984; no-target (c_hat < 0.1) on HIDDEN 1.000, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.20 / 6.98 mm.

Gates: |gap| < 0.05 on 2 judged bins -> **PASS** (worst 0.005); PARTIAL bearing median 0.750 deg (n 54) < 2.0 -> **PASS**.

### K3 (p3_results/ap0/leaf_k3/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [230, 62, 8])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 8 | 0.011 | 0.030 | +0.018 | 0.000 | 0.000 |
| [0.1, 0.2) | 1 | 0.162 | 0.204 | +0.042 | 0.000 | 0.000 |
| [0.2, 0.3) | 7 | 0.260 | 0.286 | +0.026 | 0.000 | 0.000 |
| [0.3, 0.4) | 10 | 0.332 | 0.324 | -0.008 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.431 | 0.564 | +0.133 | 0.000 | 0.000 |
| [0.5, 0.6) | 6 | 0.554 | 0.636 | +0.082 | 0.167 | 0.167 |
| [0.6, 0.7) | 10 | 0.646 | 0.722 | +0.076 | 0.300 | 0.600 |
| [0.7, 0.8) | 8 | 0.749 | 0.855 | +0.106 | 0.500 | 0.750 |
| [0.8, 0.9) | 17 | 0.850 | 0.884 | +0.034 | 0.529 | 0.941 |
| [0.9, 1.0] | 230 | 0.995 | 0.989 | -0.006 | 0.961 | 0.978 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 11 | 0.021 | 0.000 | 0.128 |
| [0.1, 0.2) | 4 | 0.146 | 0.000 | 0.227 |
| [0.2, 0.3) | 2 | 0.249 | 0.000 | 0.253 |
| [0.3, 0.4) | 7 | 0.366 | 0.000 | 0.370 |
| [0.4, 0.5) | 4 | 0.450 | 0.000 | 0.529 |
| [0.5, 0.6) | 6 | 0.547 | 0.167 | 0.411 |
| [0.6, 0.7) | 5 | 0.646 | 0.600 | 0.693 |
| [0.7, 0.8) | 5 | 0.768 | 0.800 | 0.783 |
| [0.8, 0.9) | 18 | 0.860 | 0.722 | 0.837 |
| [0.9, 1.0] | 238 | 0.992 | 0.979 | 0.980 |

ECE 0.0468.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 8 | 10.52 | 41.09 |
| [0.1, 0.2) | 1 | 1.02 | 1.02 |
| [0.2, 0.3) | 7 | 2.78 | 7.45 |
| [0.3, 0.4) | 10 | 3.61 | 5.90 |
| [0.4, 0.5) | 3 | 2.70 | 2.75 |
| [0.5, 0.6) | 6 | 2.37 | 6.33 |
| [0.6, 0.7) | 10 | 1.82 | 2.60 |
| [0.7, 0.8) | 8 | 1.64 | 2.55 |
| [0.8, 0.9) | 17 | 0.80 | 1.38 |
| [0.9, 1.0) | 230 | 0.60 | 1.04 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 230 | 0.325 | 0.667 | 0.989 |
| PARTIAL | 62 | 0.942 | 3.161 | 0.646 |
| HIDDEN | 8 | 6.798 | 22.706 | 0.030 |

Claims at T_range 0.9: n 238 (by regime [221, 17, 0]), precision at 10 mm **0.9790**, false 5 (by regime [3, 2, 0]), recall on CLEAR 0.961; no-target (c_hat < 0.1) on HIDDEN 0.875, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 2.82 / 9.00 mm.

Gates: |gap| < 0.05 on 4 judged bins -> **FAIL** (worst 0.076; failing: [0.6,0.7) gap +0.076 n 10); PARTIAL bearing median 0.942 deg (n 62) < 2.0 -> **PASS**.

### K6 (p3_results/ap0/leaf_k6/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [186, 93, 21])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 21 | 0.020 | 0.032 | +0.012 | 0.000 | 0.000 |
| [0.1, 0.2) | 3 | 0.151 | 0.127 | -0.024 | 0.000 | 0.000 |
| [0.2, 0.3) | 9 | 0.263 | 0.243 | -0.020 | 0.000 | 0.000 |
| [0.3, 0.4) | 9 | 0.340 | 0.323 | -0.017 | 0.000 | 0.000 |
| [0.4, 0.5) | 5 | 0.448 | 0.567 | +0.120 | 0.000 | 0.200 |
| [0.5, 0.6) | 12 | 0.559 | 0.611 | +0.052 | 0.083 | 0.250 |
| [0.6, 0.7) | 14 | 0.656 | 0.736 | +0.080 | 0.214 | 0.500 |
| [0.7, 0.8) | 12 | 0.744 | 0.774 | +0.030 | 0.333 | 0.750 |
| [0.8, 0.9) | 28 | 0.862 | 0.856 | -0.006 | 0.429 | 0.786 |
| [0.9, 1.0] | 187 | 0.991 | 0.971 | -0.019 | 0.914 | 0.947 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 25 | 0.033 | 0.000 | 0.072 |
| [0.1, 0.2) | 6 | 0.149 | 0.000 | 0.210 |
| [0.2, 0.3) | 3 | 0.286 | 0.000 | 0.328 |
| [0.3, 0.4) | 10 | 0.363 | 0.000 | 0.401 |
| [0.4, 0.5) | 6 | 0.469 | 0.000 | 0.471 |
| [0.5, 0.6) | 9 | 0.564 | 0.556 | 0.637 |
| [0.6, 0.7) | 8 | 0.655 | 0.500 | 0.779 |
| [0.7, 0.8) | 16 | 0.748 | 0.812 | 0.791 |
| [0.8, 0.9) | 26 | 0.854 | 0.731 | 0.827 |
| [0.9, 1.0] | 191 | 0.984 | 0.932 | 0.973 |

ECE 0.0819.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 21 | 8.11 | 40.57 |
| [0.1, 0.2) | 3 | 4.91 | 12.06 |
| [0.2, 0.3) | 9 | 3.85 | 4.42 |
| [0.3, 0.4) | 9 | 4.21 | 5.46 |
| [0.4, 0.5) | 5 | 1.85 | 4.35 |
| [0.5, 0.6) | 12 | 2.43 | 3.57 |
| [0.6, 0.7) | 14 | 1.84 | 2.51 |
| [0.7, 0.8) | 12 | 1.61 | 2.18 |
| [0.8, 0.9) | 28 | 1.00 | 1.44 |
| [0.9, 1.0) | 187 | 0.66 | 1.20 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 186 | 0.354 | 0.782 | 0.972 |
| PARTIAL | 93 | 0.929 | 2.681 | 0.646 |
| HIDDEN | 21 | 5.116 | 20.913 | 0.032 |

Claims at T_range 0.9: n 191 (by regime [171, 20, 0]), precision at 10 mm **0.9319**, false 13 (by regime [7, 6, 0]), recall on CLEAR 0.919; no-target (c_hat < 0.1) on HIDDEN 0.952, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.21 / 10.14 mm.

Gates: |gap| < 0.05 on 6 judged bins -> **FAIL** (worst 0.080; failing: [0.5,0.6) gap +0.052 n 12; [0.6,0.7) gap +0.080 n 14); PARTIAL bearing median 0.929 deg (n 93) < 2.0 -> **PASS**.

### K10 (p3_results/ap0/leaf_k10/isaac_smoke.npz) -- n 300 (CLEAR / PARTIAL / HIDDEN [134, 131, 35])

c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= 10):

| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |
|---|---|---|---|---|---|---|
| [0.0, 0.1) | 35 | 0.020 | 0.034 | +0.014 | 0.000 | 0.000 |
| [0.1, 0.2) | 7 | 0.146 | 0.143 | -0.003 | 0.000 | 0.000 |
| [0.2, 0.3) | 14 | 0.256 | 0.231 | -0.025 | 0.000 | 0.000 |
| [0.3, 0.4) | 11 | 0.334 | 0.272 | -0.062 | 0.000 | 0.000 |
| [0.4, 0.5) | 3 | 0.475 | 0.474 | -0.001 | 0.000 | 0.000 |
| [0.5, 0.6) | 22 | 0.559 | 0.569 | +0.010 | 0.045 | 0.318 |
| [0.6, 0.7) | 22 | 0.655 | 0.664 | +0.009 | 0.136 | 0.455 |
| [0.7, 0.8) | 16 | 0.742 | 0.703 | -0.039 | 0.062 | 0.750 |
| [0.8, 0.9) | 35 | 0.856 | 0.813 | -0.043 | 0.314 | 0.857 |
| [0.9, 1.0] | 135 | 0.983 | 0.949 | -0.035 | 0.822 | 0.904 |

STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):

| c_hat bin | n | mean c_hat | frac correct | mean vf |
|---|---|---|---|---|
| [0.0, 0.1) | 37 | 0.023 | 0.000 | 0.054 |
| [0.1, 0.2) | 10 | 0.130 | 0.000 | 0.191 |
| [0.2, 0.3) | 15 | 0.247 | 0.000 | 0.282 |
| [0.3, 0.4) | 6 | 0.348 | 0.000 | 0.421 |
| [0.4, 0.5) | 14 | 0.471 | 0.214 | 0.541 |
| [0.5, 0.6) | 18 | 0.547 | 0.500 | 0.673 |
| [0.6, 0.7) | 22 | 0.649 | 0.636 | 0.712 |
| [0.7, 0.8) | 15 | 0.746 | 0.733 | 0.771 |
| [0.8, 0.9) | 36 | 0.855 | 0.833 | 0.876 |
| [0.9, 1.0] | 127 | 0.977 | 0.898 | 0.965 |

ECE 0.0792.

Keypoint error |uv_pred - uv_star| px vs vf bin:

| vf bin | n | med px | p90 px |
|---|---|---|---|
| [0.0, 0.1) | 35 | 9.47 | 46.19 |
| [0.1, 0.2) | 7 | 5.76 | 11.18 |
| [0.2, 0.3) | 14 | 3.29 | 5.97 |
| [0.3, 0.4) | 11 | 2.30 | 4.70 |
| [0.4, 0.5) | 3 | 1.28 | 2.82 |
| [0.5, 0.6) | 22 | 2.48 | 3.96 |
| [0.6, 0.7) | 22 | 2.16 | 2.57 |
| [0.7, 0.8) | 16 | 1.38 | 2.27 |
| [0.8, 0.9) | 35 | 0.84 | 1.63 |
| [0.9, 1.0) | 135 | 0.69 | 1.57 |

Bearing error by regime (deg):

| regime | n | med | p95 | mean c_hat |
|---|---|---|---|---|
| CLEAR | 134 | 0.379 | 0.881 | 0.950 |
| PARTIAL | 131 | 1.092 | 3.317 | 0.583 |
| HIDDEN | 35 | 6.118 | 22.309 | 0.034 |

Claims at T_range 0.9: n 127 (by regime [111, 16, 0]), precision at 10 mm **0.8976**, false 13 (by regime [8, 5, 0]), recall on CLEAR 0.828; no-target (c_hat < 0.1) on HIDDEN 0.857, false high-confidence on HIDDEN 0.0000. CLEAR 3-D error med / p95 3.67 / 13.30 mm.

Gates: |gap| < 0.05 on 8 judged bins -> **FAIL** (worst 0.062; failing: [0.3,0.4) gap -0.062 n 11); PARTIAL bearing median 1.092 deg (n 131) < 2.0 -> **PASS**.

## Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_test_lt1m | 403 | [257, 52, 94] | 258 | 0.9961 | [1, 0, 0] | 0.992 | 2.10 / 6.59 | 0.914 / 2.288 | 0.004 | 0.0000 | 0.0260 | 0.021 | PASS | PASS |
| sphere | 300 | [185, 54, 61] | 186 | 0.9946 | [1, 0, 0] | 0.984 | 2.20 / 6.98 | 0.750 / 3.099 | 0.004 | 0.0000 | 0.0214 | 0.005 | PASS | PASS |
| K3 | 300 | [230, 62, 8] | 238 | 0.9790 | [3, 2, 0] | 0.961 | 2.82 / 9.00 | 0.942 / 3.161 | 0.030 | 0.0000 | 0.0468 | 0.076 | FAIL | PASS |
| K6 | 300 | [186, 93, 21] | 191 | 0.9319 | [7, 6, 0] | 0.919 | 3.21 / 10.14 | 0.929 / 2.681 | 0.032 | 0.0000 | 0.0819 | 0.080 | FAIL | PASS |
| K10 | 300 | [134, 131, 35] | 127 | 0.8976 | [8, 5, 0] | 0.828 | 3.67 / 13.30 | 1.092 / 3.317 | 0.034 | 0.0000 | 0.0792 | 0.062 | FAIL | PASS |

## Spot-check (GT white +, student gold +, 6x)

**sphere** -> `p3_results/ap0/student_retrain/acceptance_seed20260903/spotcheck/sphere`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 283 | CLEAR | 1.00 | 0.30 | 1.5 | 1.000 | 0.13 | 0.2 | CLAIMED | CLEAR_frame0283_vf1.00_c1.00_CLAIMED.png |
| 164 | CLEAR | 1.00 | 0.86 | 3.5 | 1.000 | 0.23 | 0.4 | CLAIMED | CLEAR_frame0164_vf1.00_c1.00_CLAIMED.png |
| 116 | CLEAR | 1.00 | 0.80 | 2.2 | 1.000 | 0.16 | 0.3 | CLAIMED | CLEAR_frame0116_vf1.00_c1.00_CLAIMED.png |
| 193 | CLEAR | 1.00 | 1.01 | 6.3 | 1.000 | 0.35 | 1.0 | CLAIMED | CLEAR_frame0193_vf1.00_c1.00_CLAIMED.png |
| 240 | PARTIAL | 0.58 | 0.50 | 4.2 | 0.337 | 0.48 | 0.7 | WITHHELD | PARTIAL_frame0240_vf0.58_c0.34_WITHHELD.png |
| 215 | PARTIAL | 0.63 | 0.72 | 5.6 | 0.534 | 0.44 | 1.1 | WITHHELD | PARTIAL_frame0215_vf0.63_c0.53_WITHHELD.png |
| 92 | PARTIAL | 0.16 | 0.30 | 66.7 | 0.149 | 1.98 | 3.0 | WITHHELD | PARTIAL_frame0092_vf0.16_c0.15_WITHHELD.png |
| 278 | PARTIAL | 0.33 | 0.29 | 94.8 | 0.372 | 1.05 | 1.6 | WITHHELD | PARTIAL_frame0278_vf0.33_c0.37_WITHHELD.png |
| 66 | HIDDEN | 0.00 | 0.79 | 460.4 | 0.002 | 12.68 | 20.4 | WITHHELD NO-TARGET | HIDDEN_frame0066_vf0.00_c0.00_WITHHELD.png |
| 114 | HIDDEN | 0.00 | 1.37 | 1652.8 | 0.001 | 76.14 | 237.0 | WITHHELD NO-TARGET | HIDDEN_frame0114_vf0.00_c0.00_WITHHELD.png |
| 72 | HIDDEN | 0.00 | 0.29 | 173.2 | 0.001 | 4.94 | 7.4 | WITHHELD NO-TARGET | HIDDEN_frame0072_vf0.00_c0.00_WITHHELD.png |
| 226 | HIDDEN | 0.00 | 0.62 | 644.0 | 0.003 | 8.72 | 17.3 | WITHHELD NO-TARGET | HIDDEN_frame0226_vf0.00_c0.00_WITHHELD.png |

**K3** -> `p3_results/ap0/student_retrain/acceptance_seed20260903/spotcheck/K3`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 50 | CLEAR | 1.00 | 0.36 | 0.9 | 1.000 | 0.06 | 0.1 | CLAIMED | CLEAR_frame0050_vf1.00_c1.00_CLAIMED.png |
| 286 | CLEAR | 1.00 | 0.78 | 2.5 | 1.000 | 0.18 | 0.3 | CLAIMED | CLEAR_frame0286_vf1.00_c1.00_CLAIMED.png |
| 142 | CLEAR | 0.95 | 1.06 | 5.2 | 0.953 | 0.28 | 0.8 | CLAIMED | CLEAR_frame0142_vf0.95_c0.95_CLAIMED.png |
| 215 | CLEAR | 1.00 | 0.73 | 3.4 | 0.999 | 0.27 | 0.6 | CLAIMED | CLEAR_frame0215_vf1.00_c1.00_CLAIMED.png |
| 137 | PARTIAL | 0.83 | 0.78 | 6.5 | 0.999 | 0.48 | 0.8 | CLAIMED | PARTIAL_frame0137_vf0.83_c1.00_CLAIMED.png |
| 49 | PARTIAL | 0.45 | 0.50 | 16.8 | 0.424 | 1.84 | 2.8 | WITHHELD | PARTIAL_frame0049_vf0.45_c0.42_WITHHELD.png |
| 17 | PARTIAL | 0.83 | 0.51 | 6.4 | 0.830 | 0.69 | 1.0 | WITHHELD | PARTIAL_frame0017_vf0.83_c0.83_WITHHELD.png |
| 64 | PARTIAL | 0.38 | 0.85 | 19.1 | 0.353 | 1.19 | 2.1 | WITHHELD | PARTIAL_frame0064_vf0.38_c0.35_WITHHELD.png |
| 296 | HIDDEN | 0.00 | 0.31 | 86.9 | 0.001 | 4.93 | 7.5 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 227 | HIDDEN | 0.00 | 0.34 | 2274.4 | 0.000 | 22.92 | 38.2 | WITHHELD NO-TARGET | HIDDEN_frame0227_vf0.00_c0.00_WITHHELD.png |
| 216 | HIDDEN | 0.00 | 0.42 | 1113.4 | 0.000 | 19.77 | 43.3 | WITHHELD NO-TARGET | HIDDEN_frame0216_vf0.00_c0.00_WITHHELD.png |
| 22 | HIDDEN | 0.05 | 0.49 | 67.1 | 0.159 | 5.10 | 7.6 | WITHHELD | HIDDEN_frame0022_vf0.05_c0.16_WITHHELD.png |

**K6** -> `p3_results/ap0/student_retrain/acceptance_seed20260903/spotcheck/K6`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 118 | CLEAR | 1.00 | 1.04 | 6.7 | 0.998 | 0.37 | 1.0 | CLAIMED | CLEAR_frame0118_vf1.00_c1.00_CLAIMED.png |
| 61 | CLEAR | 1.00 | 0.80 | 3.7 | 0.965 | 0.26 | 0.4 | CLAIMED | CLEAR_frame0061_vf1.00_c0.97_CLAIMED.png |
| 125 | CLEAR | 1.00 | 0.32 | 4.3 | 0.963 | 0.77 | 1.3 | CLAIMED | CLEAR_frame0125_vf1.00_c0.96_CLAIMED.png |
| 257 | CLEAR | 0.99 | 0.29 | 2.8 | 1.000 | 0.46 | 0.7 | CLAIMED | CLEAR_frame0257_vf0.99_c1.00_CLAIMED.png |
| 14 | PARTIAL | 0.61 | 0.32 | 6.1 | 0.552 | 1.08 | 1.8 | WITHHELD | PARTIAL_frame0014_vf0.61_c0.55_WITHHELD.png |
| 178 | PARTIAL | 0.29 | 0.92 | 92.6 | 0.091 | 1.94 | 3.8 | WITHHELD NO-TARGET | PARTIAL_frame0178_vf0.29_c0.09_WITHHELD.png |
| 189 | PARTIAL | 0.67 | 1.07 | 5.2 | 0.898 | 0.26 | 0.6 | WITHHELD | PARTIAL_frame0189_vf0.67_c0.90_WITHHELD.png |
| 273 | PARTIAL | 0.67 | 0.59 | 9.9 | 0.821 | 0.96 | 2.1 | WITHHELD | PARTIAL_frame0273_vf0.67_c0.82_WITHHELD.png |
| 294 | HIDDEN | 0.00 | 0.49 | 150.4 | 0.005 | 3.27 | 5.0 | WITHHELD NO-TARGET | HIDDEN_frame0294_vf0.00_c0.01_WITHHELD.png |
| 267 | HIDDEN | 0.00 | 0.66 | 860.8 | 0.000 | 18.13 | 39.6 | WITHHELD NO-TARGET | HIDDEN_frame0267_vf0.00_c0.00_WITHHELD.png |
| 121 | HIDDEN | 0.00 | 0.65 | 144.2 | 0.019 | 9.25 | 21.6 | WITHHELD NO-TARGET | HIDDEN_frame0121_vf0.00_c0.02_WITHHELD.png |
| 210 | HIDDEN | 0.07 | 0.81 | 71.6 | 0.010 | 4.90 | 8.1 | WITHHELD NO-TARGET | HIDDEN_frame0210_vf0.07_c0.01_WITHHELD.png |

**K10** -> `p3_results/ap0/student_retrain/acceptance_seed20260903/spotcheck/K10`

| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |
|---|---|---|---|---|---|---|---|---|---|
| 184 | CLEAR | 0.96 | 0.82 | 2.4 | 0.962 | 0.17 | 0.3 | CLAIMED | CLEAR_frame0184_vf0.96_c0.96_CLAIMED.png |
| 284 | CLEAR | 1.00 | 0.54 | 1.6 | 0.886 | 0.17 | 0.3 | WITHHELD | CLEAR_frame0284_vf1.00_c0.89_WITHHELD.png |
| 269 | CLEAR | 1.00 | 0.42 | 3.0 | 0.985 | 0.40 | 0.8 | CLAIMED | CLEAR_frame0269_vf1.00_c0.98_CLAIMED.png |
| 125 | CLEAR | 0.92 | 0.32 | 4.0 | 0.789 | 0.71 | 1.2 | WITHHELD | CLEAR_frame0125_vf0.92_c0.79_WITHHELD.png |
| 183 | PARTIAL | 0.87 | 0.71 | 3.3 | 0.999 | 0.27 | 0.6 | CLAIMED | PARTIAL_frame0183_vf0.87_c1.00_CLAIMED.png |
| 16 | PARTIAL | 0.74 | 0.31 | 7.8 | 0.837 | 1.41 | 2.3 | WITHHELD | PARTIAL_frame0016_vf0.74_c0.84_WITHHELD.png |
| 186 | PARTIAL | 0.86 | 0.42 | 1.5 | 0.939 | 0.20 | 0.5 | CLAIMED | PARTIAL_frame0186_vf0.86_c0.94_CLAIMED.png |
| 278 | PARTIAL | 0.68 | 1.02 | 19.3 | 0.920 | 1.02 | 2.6 | CLAIMED | PARTIAL_frame0278_vf0.68_c0.92_CLAIMED.png |
| 296 | HIDDEN | 0.00 | 0.31 | 94.7 | 0.001 | 2.45 | 3.7 | WITHHELD NO-TARGET | HIDDEN_frame0296_vf0.00_c0.00_WITHHELD.png |
| 99 | HIDDEN | 0.04 | 0.31 | 922.3 | 0.001 | 6.12 | 9.2 | WITHHELD NO-TARGET | HIDDEN_frame0099_vf0.04_c0.00_WITHHELD.png |
| 39 | HIDDEN | 0.00 | 0.51 | 129.5 | 0.006 | 3.38 | 5.1 | WITHHELD NO-TARGET | HIDDEN_frame0039_vf0.00_c0.01_WITHHELD.png |
| 122 | HIDDEN | 0.00 | 0.42 | 993.7 | 0.001 | 20.38 | 45.9 | WITHHELD NO-TARGET | HIDDEN_frame0122_vf0.00_c0.00_WITHHELD.png |

Wall-clock 4 s.
