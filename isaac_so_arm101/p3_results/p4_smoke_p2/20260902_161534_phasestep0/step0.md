# STEP 0 -- bearing error of the Phase B keypoint (deg), seed 20260902

Bearing = angle between the back-projected keypoint ray and the GT centre direction from `point_cam_star`. Defined on every frame (it never touches `uv_star`, so the 98 NaN-label frames are included).

## Pooled over all four splits

**aggregate**

| population | n | median deg | p95 deg |
|---|---|---|---|
| CLEAR (reference) | 3004 | 0.170 | 0.392 |
| PARTIAL vf [0.00,0.25) | 123 | 1.200 | 3.557 |
| PARTIAL vf [0.25,0.50) | 189 | 0.682 | 2.044 |
| PARTIAL vf [0.50,0.75) | 226 | 0.459 | 1.414 |
| PARTIAL vf [0.75,0.90) | 142 | 0.320 | 0.800 |
| PARTIAL all | 680 | 0.541 | 2.117 |
| HIDDEN in-frustum | 715 | 2.888 | 21.455 |
| HIDDEN out-of-frustum | 601 | 63.466 | 168.540 |

**< 1.0 m**

| population | n | median deg | p95 deg |
|---|---|---|---|
| CLEAR (reference) | 2810 | 0.170 | 0.394 |
| PARTIAL vf [0.00,0.25) | 109 | 1.227 | 3.147 |
| PARTIAL vf [0.25,0.50) | 178 | 0.697 | 2.019 |
| PARTIAL vf [0.50,0.75) | 214 | 0.475 | 1.445 |
| PARTIAL vf [0.75,0.90) | 140 | 0.325 | 0.803 |
| PARTIAL all | 641 | 0.545 | 2.092 |
| HIDDEN in-frustum | 674 | 2.860 | 18.174 |
| HIDDEN out-of-frustum | 376 | 65.276 | 170.547 |

## Test split only

**aggregate**

| population | n | median deg | p95 deg |
|---|---|---|---|
| CLEAR (reference) | 281 | 0.171 | 0.394 |
| PARTIAL vf [0.00,0.25) | 11 | 2.021 | 3.419 |
| PARTIAL vf [0.25,0.50) | 16 | 0.753 | 2.047 |
| PARTIAL vf [0.50,0.75) | 23 | 0.507 | 1.691 |
| PARTIAL vf [0.75,0.90) | 9 | 0.478 | 0.832 |
| PARTIAL all | 59 | 0.690 | 2.159 |
| HIDDEN in-frustum | 62 | 3.134 | 19.887 |
| HIDDEN out-of-frustum | 58 | 57.015 | 159.273 |

**< 1.0 m**

| population | n | median deg | p95 deg |
|---|---|---|---|
| CLEAR (reference) | 258 | 0.174 | 0.396 |
| PARTIAL vf [0.00,0.25) | 8 | 2.024 | 2.375 |
| PARTIAL vf [0.25,0.50) | 14 | 0.836 | 2.062 |
| PARTIAL vf [0.50,0.75) | 21 | 0.507 | 1.730 |
| PARTIAL vf [0.75,0.90) | 9 | 0.478 | 0.832 |
| PARTIAL all | 52 | 0.704 | 2.107 |
| HIDDEN in-frustum | 59 | 3.217 | 20.387 |
| HIDDEN out-of-frustum | 34 | 60.262 | 163.430 |

## Test CLEAR bearing by range bin

| range m | n | median deg | p95 deg |
|---|---|---|---|
| [0.25,0.5) | 134 | 0.145 | 0.391 |
| [0.5,0.75) | 80 | 0.181 | 0.383 |
| [0.75,1.0) | 44 | 0.259 | 0.490 |
| [1.0,2.6) | 23 | 0.152 | 0.312 |

## Test PARTIAL bearing by range bin

| range m | n | median deg | p95 deg |
|---|---|---|---|
| [0.25,0.5) | 21 | 1.060 | 2.157 |
| [0.5,0.75) | 17 | 0.551 | 1.340 |
| [0.75,1.0) | 14 | 0.518 | 1.828 |
| [1.0,2.6) | 7 | 0.637 | 3.424 |
