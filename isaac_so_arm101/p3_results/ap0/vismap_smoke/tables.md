# AP-0 visibility map -- 3 configs x <= 3000 in-frustum poses, K [3, 6, 10], seed 20260905

Pool 200000 uniform envelope draws (32958 with the lens below the plate dropped). Every evaluated pose has the target IN FRUSTUM. Regime: vf < 0.1 HIDDEN, > 0.9 CLEAR. Gradient: 12 single-joint perturbations of +-0.05 rad, |dvf| = max (mean beside it); learnable = |dvf| > 0.02; 'ss' = the same on a x4 sub-pixel raster. Line search: 28 directions x steps of 0.025 rad to 0.5 rad, clipped to the envelope; 'nn' = nearest SAMPLED pose (density-limited). Distances in rad, Euclidean over the 6 left joints.

Target range over the evaluated viewpoints: p10 0.223  med 0.371  p90 0.510 m (one pixel of a 25 mm target is 1.0 % of its footprint at the median range).

## Per K (leaves, paired: K=3 c K=6 c K=10 on one draw). K = 0 is the same viewpoints with NO leaves: edge clipping alone.

Unclipped viewpoints (whole silhouette inside the image, no leaves): 81.3 % of the in-frustum sample. Gradient and line-search populations are PARTIAL/HIDDEN BY LEAVES on unclipped viewpoints (base and perturbed), so their |dvf| is occlusion only.

| K | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | PARTIAL: config has CLEAR % | to CLEAR (line search) med / p90 rad | found <= 0.25 / <= 0.5 rad % | to CLEAR (nn) med rad | learnable % max / mean | learnable ss % max / mean | med max\|dvf\| px / ss | HOME: CLEAR / PARTIAL / HIDDEN / OUT % of configs | HIDDEN -> PARTIAL med / p90 rad (found <= 0.5 %) | HIDDEN -> non-HIDDEN med / p90 rad (found <= 0.5 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (no leaves) | 9000 | 85.3 | 14.7 | 0.0 | - | - | - | - | - | - | - | 67 / 33 / 0 / 0 | - | - |
| 3 | 9000 | 53.6 | 37.6 | 8.8 | 100.0 | 0.175 / 0.375 | 59.7 / 86.8 | 0.479 | 99.4 / 83.8 | 97.2 / 72.6 | 0.088 / 0.080 | 67 / 0 / 33 / 0 | 0.075 / 0.350 (95) | 0.075 / 0.360 (97) |
| 6 | 9000 | 53.3 | 37.8 | 8.9 | 100.0 | 0.175 / 0.375 | 60.0 / 86.9 | 0.479 | 99.4 / 84.1 | 97.3 / 72.9 | 0.089 / 0.081 | 67 / 0 / 33 / 0 | 0.075 / 0.350 (95) | 0.075 / 0.357 (98) |
| 10 | 9000 | 30.5 | 50.5 | 19.0 | 100.0 | 0.150 / 0.375 | 63.5 / 87.6 | 0.534 | 98.5 / 76.9 | 93.2 / 70.8 | 0.086 / 0.080 | 0 / 67 / 33 / 0 | 0.113 / 0.300 (95) | 0.100 / 0.325 (95) |

## Controls on the same instrument (the pilot's sphere occluder)

| control | configs planned | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | learnable % max / mean | learnable ss % max / mean | med max\|dvf\| px / ss | p90 max\|dvf\| px / ss |
|---|---|---|---|---|---|---|---|---|---|
| sphere_ray | 3/3 | 9000 | 0.1 | 95.4 | 4.5 | 95.6 / 63.1 | 81.4 / 49.3 | 0.054 / 0.044 | 0.096 / 0.090 |
| sphere_world | 3/3 | 9000 | 71.2 | 22.1 | 6.7 | 100.0 / 98.1 | 100.0 / 97.1 | 0.198 / 0.191 | 0.556 / 0.558 |

Noise floor from the sphere-ray control (its max|dvf| p95): pixel raster 0.113, x4 raster 0.108. Leaf PARTIAL viewpoints above that floor:

| K | above px floor % | above ss floor % |
|---|---|---|
| 3 | 34.1 | 32.0 |
| 6 | 34.5 | 32.4 |
| 10 | 38.3 | 38.0 |

max|dvf| by the target's off-axis angle theta (median over unclipped PARTIAL viewpoints; px raster / x4 raster). The control's residual is perspective: the pilot's sphere is re-planted with a lateral offset along CAMERA x/y, so its coverage is not exactly similar off-axis.

| theta deg | K3 | K6 | K10 | sphere_ray | sphere_world |
|---|---|---|---|---|---|
| [0, 15) | 0.125 / 0.119 (n 97) | 0.127 / 0.120 (n 99) | 0.133 / 0.127 (n 161) | 0.038 / 0.019 (n 204) | 0.213 / 0.207 (n 89) |
| [15, 30) | 0.092 / 0.085 (n 275) | 0.092 / 0.086 (n 277) | 0.092 / 0.086 (n 497) | 0.051 / 0.038 (n 574) | 0.226 / 0.229 (n 280) |
| [30, 53) | 0.079 / 0.070 (n 308) | 0.080 / 0.070 (n 314) | 0.073 / 0.068 (n 600) | 0.060 / 0.053 (n 646) | 0.166 / 0.171 (n 222) |

## Pre-registered gates

| gate | value | verdict |
|---|---|---|
| K3_path_exists_ge_0p80 | 1.0000 | PASS |
| K3_learnable_ge_0p50 | 0.9941 | PASS |
| K6_path_exists_ge_0p80 | 1.0000 | PASS |
| K6_learnable_ge_0p50 | 0.9942 | PASS |
| K10_path_exists_ge_0p80 | 1.0000 | PASS |
| K10_learnable_ge_0p50 | 0.9849 | PASS |
| K6_home_partial_in_20_60pct | 0.0000 | FAIL |
| control_sphere_ray_learnable_approx_0 | 0.9558 | FAIL |
| control_sphere_ray_learnable_approx_0_ss | 0.8142 | FAIL |

Literal-function check: float64 batched == `occluders.leaf_visible_fraction` on 120/120 (config, pose, K) triples (0 mismatches); float32 production path disagrees on 0/120 pixel counts, worst |dvf| 0.0000; sphere path (controls) exact on 10/10.

Wall-clock 18 s on cuda (NVIDIA GeForce RTX 5070 Laptop GPU).
