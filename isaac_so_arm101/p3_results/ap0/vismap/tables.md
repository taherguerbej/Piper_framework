# AP-0 visibility map -- 200 configs x <= 20000 in-frustum poses, K [3, 6, 10], seed 20260905

Pool 1500000 uniform envelope draws (248171 with the lens below the plate dropped). Every evaluated pose has the target IN FRUSTUM. Regime: vf < 0.1 HIDDEN, > 0.9 CLEAR. Gradient: 12 single-joint perturbations of +-0.05 rad, |dvf| = max (mean beside it); learnable = |dvf| > 0.02; 'ss' = the same on a x4 sub-pixel raster. Line search: 28 directions x steps of 0.025 rad to 0.5 rad, clipped to the envelope; 'nn' = nearest SAMPLED pose (density-limited). Distances in rad, Euclidean over the 6 left joints.

Target range over the evaluated viewpoints: p10 0.197  med 0.323  p90 0.461 m (one pixel of a 25 mm target is 0.7 % of its footprint at the median range).

## Per K (leaves, paired: K=3 c K=6 c K=10 on one draw). K = 0 is the same viewpoints with NO leaves: edge clipping alone.

Unclipped viewpoints (whole silhouette inside the image, no leaves): 78.8 % of the in-frustum sample. Gradient and line-search populations are PARTIAL/HIDDEN BY LEAVES on unclipped viewpoints (base and perturbed), so their |dvf| is occlusion only.

| K | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | PARTIAL: config has CLEAR % | to CLEAR (line search) med / p90 rad | found <= 0.25 / <= 0.5 rad % | to CLEAR (nn) med rad | learnable % max / mean | learnable ss % max / mean | med max\|dvf\| px / ss | HOME: CLEAR / PARTIAL / HIDDEN / OUT % of configs | HIDDEN -> PARTIAL med / p90 rad (found <= 0.5 %) | HIDDEN -> non-HIDDEN med / p90 rad (found <= 0.5 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (no leaves) | 3952870 | 83.6 | 16.4 | 0.0 | - | - | - | - | - | - | - | 86 / 5 / 0 / 9 | - | - |
| 3 | 3952870 | 66.6 | 30.2 | 3.2 | 100.0 | 0.125 / 0.350 | 65.6 / 82.3 | 0.323 | 97.8 / 65.9 | 90.1 / 58.8 | 0.070 / 0.063 | 66 / 21 / 4 / 9 | 0.075 / 0.225 (99) | 0.075 / 0.225 (99) |
| 6 | 3952870 | 53.8 | 39.2 | 7.0 | 100.0 | 0.125 / 0.350 | 64.1 / 80.5 | 0.355 | 97.3 / 64.9 | 89.1 / 57.8 | 0.068 / 0.062 | 52 / 32 / 6 / 9 | 0.075 / 0.250 (97) | 0.075 / 0.250 (97) |
| 10 | 3952870 | 39.2 | 47.2 | 13.6 | 100.0 | 0.125 / 0.350 | 60.9 / 77.1 | 0.395 | 97.7 / 66.5 | 89.7 / 59.0 | 0.070 / 0.064 | 36 / 43 / 12 / 9 | 0.075 / 0.275 (95) | 0.075 / 0.275 (95) |

## Controls on the same instrument (the pilot's sphere occluder)

| control | configs planned | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | learnable % max / mean | learnable ss % max / mean | med max\|dvf\| px / ss | p90 max\|dvf\| px / ss |
|---|---|---|---|---|---|---|---|---|---|
| sphere_ray | 200/200 | 3952870 | 6.9 | 80.2 | 12.9 | 91.6 / 47.2 | 75.2 / 37.4 | 0.044 / 0.035 | 0.084 / 0.079 |
| sphere_world | 200/200 | 3952870 | 59.2 | 29.1 | 11.7 | 100.0 / 96.2 | 99.8 / 94.8 | 0.173 / 0.170 | 0.435 / 0.433 |

Noise floor from the sphere-ray control (its max|dvf| p95): pixel raster 0.101, x4 raster 0.096. Leaf PARTIAL viewpoints above that floor:

| K | above px floor % | above ss floor % |
|---|---|---|
| 3 | 34.0 | 34.1 |
| 6 | 32.1 | 32.2 |
| 10 | 33.6 | 33.7 |

max|dvf| by the target's off-axis angle theta (median over unclipped PARTIAL viewpoints; px raster / x4 raster). The control's residual is perspective: the pilot's sphere is re-planted with a lateral offset along CAMERA x/y, so its coverage is not exactly similar off-axis.

| theta deg | K3 | K6 | K10 | sphere_ray | sphere_world |
|---|---|---|---|---|---|
| [0, 15) | 0.086 / 0.080 (n 19376) | 0.080 / 0.074 (n 32514) | 0.084 / 0.078 (n 46782) | 0.032 / 0.020 (n 67242) | 0.205 / 0.203 (n 47544) |
| [15, 30) | 0.075 / 0.069 (n 59796) | 0.072 / 0.065 (n 100467) | 0.075 / 0.069 (n 144403) | 0.046 / 0.037 (n 208083) | 0.184 / 0.182 (n 137771) |
| [30, 53) | 0.061 / 0.056 (n 66234) | 0.061 / 0.056 (n 112012) | 0.063 / 0.058 (n 161347) | 0.048 / 0.041 (n 177643) | 0.153 / 0.151 (n 129750) |

## Pre-registered gates

| gate | value | verdict |
|---|---|---|
| K3_path_exists_ge_0p80 | 1.0000 | PASS |
| K3_learnable_ge_0p50 | 0.9783 | PASS |
| K6_path_exists_ge_0p80 | 1.0000 | PASS |
| K6_learnable_ge_0p50 | 0.9735 | PASS |
| K10_path_exists_ge_0p80 | 1.0000 | PASS |
| K10_learnable_ge_0p50 | 0.9772 | PASS |
| K6_home_partial_in_20_60pct | 0.3250 | PASS |
| control_sphere_ray_learnable_approx_0 | 0.9163 | FAIL |
| control_sphere_ray_learnable_approx_0_ss | 0.7516 | FAIL |

Literal-function check: float64 batched == `occluders.leaf_visible_fraction` on 800/800 (config, pose, K) triples (0 mismatches); float32 production path disagrees on 4/800 pixel counts, worst |dvf| 0.0006; sphere path (controls) exact on 100/100.

Wall-clock 4636 s on cuda (NVIDIA GeForce RTX 5070 Laptop GPU).
