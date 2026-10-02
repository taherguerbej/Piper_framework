### (d) comparator — executable fraction at the take-over pose vs HOME

16 unit directions on the tangent plane, executable = executed/commanded > 0.5 under the (o) joint-bound projection (`ap1_common.wall_project`, rho 0.3, lam 0.02, margin 0.05 rad) at the cell's own OSC box. Pooled over 6 drivers x 3 seeds x 128 envs; the take-over pose is `q_left[ctrl_start - 1]`, the state `q_meas` reads at take-over.

| pose set | n poses | executable fraction med | p10 | mean | isotropy med | frac of poses fully isotropic (min ratio > bar) | blocked poses (frac < 0.5) |
|---|---|---|---|---|---|---|---|
| take-over | 2304 | 1.000 | 0.812 | 0.929 | 0.617 | 0.550 | 0.000 |
| HOME | 2304 | 1.000 | 1.000 | 1.000 | 0.965 | 0.992 | 0.000 |

PARTIAL-start envs only (the population RECOVER exists for):

| pose set | n poses | executable fraction med | mean | isotropy med |
|---|---|---|---|---|
| take-over | 435 | 0.875 | 0.920 | 0.285 |
| HOME | 435 | 1.000 | 1.000 | 0.956 |

Walls at the take-over poses, by commanded direction (0 deg = +rt, 90 deg = +up):

| direction | executed/commanded mean | frac < 0.5 | wall share j1..j6 |
|---|---|---|---|
| 0 deg | 0.601 | 0.242 | 0.00 0.38 0.00 1.00 0.00 0.00 |
| 22 deg | 0.491 | 0.385 | 0.00 0.37 0.00 1.00 0.00 0.00 |
| 45 deg | 0.611 | 0.323 | 0.00 0.36 0.00 1.00 0.00 0.00 |
| 68 deg | 0.810 | 0.054 | 0.00 0.35 0.00 1.00 0.00 0.00 |
| 90 deg | 0.947 | 0.000 | 0.00 0.33 0.00 1.00 0.00 0.00 |
| 112 deg | 0.995 | 0.000 | 0.00 0.43 0.00 0.28 0.00 0.00 |
| 135 deg | 0.993 | 0.000 | 0.00 0.60 0.05 0.00 0.00 0.00 |
| 158 deg | 0.971 | 0.000 | 0.00 0.62 0.05 0.00 0.00 0.00 |
| 180 deg | 0.943 | 0.029 | 0.00 0.62 0.05 0.00 0.00 0.00 |
| 202 deg | 0.918 | 0.055 | 0.00 0.63 0.05 0.00 0.00 0.00 |
| 225 deg | 0.933 | 0.052 | 0.00 0.64 0.05 0.00 0.00 0.00 |
| 248 deg | 0.964 | 0.000 | 0.00 0.65 0.05 0.00 0.00 0.00 |
| 270 deg | 0.989 | 0.000 | 0.00 0.67 0.05 0.00 0.00 0.00 |
| 292 deg | 0.991 | 0.002 | 0.00 0.57 0.05 0.72 0.00 0.00 |
| 315 deg | 0.928 | 0.000 | 0.00 0.40 0.00 1.00 0.00 0.00 |
| 338 deg | 0.783 | 0.002 | 0.00 0.38 0.00 1.00 0.00 0.00 |

FK self-check: the FK range at the take-over pose against the cell's logged `range_m`, max 0.003 mm over every pose.

**Decision:** take-over is BELOW HOME: the entry pose is NOT the lever, (d) stops here

Mean executable fraction take-over 0.929 vs HOME 1.000 (delta -0.071); on PARTIAL starts 0.920 vs 1.000.
