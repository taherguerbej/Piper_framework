# P4 Phase C -- gates at the val-selected step (best VAL CLEAR 3-D median)

Gates judged on the **< 1.0 m** test population; aggregate is context. T_range 0.9, T_none 0.1, T_bearing 0.15, none tuned here.

## Gc1 -- precision of the range claim (PASS >= 0.98), < 1.0 m test population

| seed | sel. step | claims | prec @10 mm | verdict | false @10 mm | of which CLEAR / PARTIAL / HIDDEN | prec @20 mm | recall (true CLEAR) |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 6000 (binding) | 256 | **0.9961** | **PASS** | 1 | 0 / 1 / 0 | 1.0000 | 0.9883 |
| 20260902 | 4750 | 253 | **0.9960** | **PASS** | 1 | 1 / 0 / 0 | 1.0000 | 0.9844 |
| 20260903 | 5500 | 255 | **0.9961** | **PASS** | 1 | 1 / 0 / 0 | 1.0000 | 0.9883 |

Pre-registered ceiling under a PERFECT confidence oracle: **0.988-0.992** (STEP22 section 2.3), spent by the position head's tail. Observed Gc1 min/max **0.9960 / 0.9961**.

**Aggregate (context, all ranges):**

| seed | claims | prec @10 mm | false @10 mm | CLEAR / PARTIAL / HIDDEN | prec @20 mm |
|---|---|---|---|---|---|
| 20260901 | 279 | 0.9964 | 1 | 0 / 1 / 0 | 1.0000 |
| 20260902 | 276 | 0.9964 | 1 | 1 / 0 / 0 | 1.0000 |
| 20260903 | 278 | 0.9892 | 3 | 3 / 0 / 0 | 1.0000 |

## Gc2 -- no CLEAR regression, < 1.0 m test CLEAR

Reference (Phase B head (b), STEP22 section 2.2): median [1.47, 1.54, 1.63], p95 [5.11, 5.26, 5.71].
Trigger = NON-OVERLAPPING RANGES IN THE WORSE DIRECTION. Anything short of that is *within noise, reported*.

| run set | median mm (3 runs) | p95 mm (3 runs) | median non-overlap worse? | p95 non-overlap worse? |
|---|---|---|---|---|
| Phase B (reference) | [1.47, 1.54, 1.63] | [5.11, 5.26, 5.71] | -- | -- |
| Phase C (+HIDDEN +L_conf) | [1.83, 1.21, 1.71] | [5.3, 2.93, 5.56] | **no** | **no** |

**Gc2 verdict vs Phase B reference: PASS -- within noise.**

## Gc2 vs the STEP23 Phase C reference (< 1.0 m test CLEAR; worse direction only)

The Phase B reference no longer applies once the labels move; this is the comparator.

| run set | median mm (per seed) | p95 mm (per seed) | n CLEAR (< 1.0 m test) |
|---|---|---|---|
| STEP23 Phase C (reference) | [1.812, 1.211, 1.213] | [4.605, 4.084, 4.143] | [258, 258, 258] |
| this run set | [1.833, 1.206, 1.706] | [5.296, 2.934, 5.56] | [257, 257, 257] |

median non-overlap worse: **False**   p95 non-overlap worse: **False**

**Gc2 verdict vs STEP23 Phase C: PASS -- within noise.**

## Gc1 leaks as k / N per regime, < 1.0 m test population, with attribution

claims = frames of that regime with c_hat >= T_range; false = claimed AND 3-D error > 10 mm. N_frames is the regime's size in the < 1.0 m test population.

| seed | N test <1m | CLEAR claims/N_frames (false) | PARTIAL claims/N_frames (false) | HIDDEN claims/N_frames (false) |
|---|---|---|---|---|
| 20260901 | 403 | 254 / 257 (0) | 2 / 52 (1) | 0 / 94 (0) |
| 20260902 | 403 | 253 / 257 (1) | 0 / 52 (0) | 0 / 94 (0) |
| 20260903 | 403 | 254 / 257 (1) | 1 / 52 (0) | 0 / 94 (0) |

Every claim that is either on a non-CLEAR frame or wrong by > 10 mm (attribution):

| seed | frame | regime | vf | err mm | c_hat | LD-1 frame? |
|---|---|---|---|---|---|---|
| 20260901 | 1513 | PARTIAL | 0.712 | 15.3 | 0.9234 | no |
| 20260901 | 4221 | PARTIAL | 0.821 | 3.0 | 0.9120 | no |
| 20260902 | 3714 | CLEAR | 1.000 | 12.9 | 0.9557 | no |
| 20260903 | 3714 | CLEAR | 1.000 | 11.8 | 0.9836 | no |
| 20260903 | 4221 | PARTIAL | 0.821 | 6.4 | 0.9099 | no |

## LD-1 table -- all 22 frames, per seed, val-selected checkpoint

Question: with honest labels, does the head stop claiming them? `named` = STEP23 section 5 frames.

### seed 20260901

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 0.031 | HIDDEN | 0.32 | 0.0014 | withheld | 207.2 | 19.77 |
| 602 | train | step22 |  | 0.212 | PARTIAL | 0.33 | 0.2814 | withheld | 21.3 | 3.31 |
| 608 | train | step22 |  | 0.398 | PARTIAL | 0.31 | 0.4218 | withheld | 13.9 | 2.45 |
| 883 | ood | periphery |  | 0.692 | PARTIAL | 0.39 | 0.9999 | **CLAIMED** | 6.5 | 0.94 |
| 977 | train | step22 |  | 0.136 | PARTIAL | 0.51 | 0.1300 | withheld | 709.1 | 5.12 |
| 1589 | ood | step22 | **Y** | 0.307 | PARTIAL | 0.42 | 0.9122 | **CLAIMED** | 13.9 | 1.84 |
| 1641 | train | step22 |  | 0.319 | PARTIAL | 0.33 | 0.6329 | withheld | 10.9 | 1.83 |
| 1647 | train | periphery |  | 0.765 | PARTIAL | 0.56 | 0.8958 | withheld | 4.1 | 0.42 |
| 1781 | train | periphery |  | 0.645 | PARTIAL | 0.31 | 0.8645 | withheld | 10.6 | 1.85 |
| 2014 | test | step22 | **Y** | 0.039 | HIDDEN | 0.33 | 0.0707 | withheld | 410.7 | 8.07 |
| 2292 | train | step22 |  | 0.343 | PARTIAL | 0.52 | 0.4252 | withheld | 403.0 | 0.61 |
| 2294 | train | step22 |  | 0.148 | PARTIAL | 0.29 | 0.2627 | withheld | 17.5 | 3.24 |
| 2362 | train | periphery |  | 0.494 | PARTIAL | 0.30 | 0.6070 | withheld | 9.1 | 1.70 |
| 2763 | train | step22 | **Y** | 0.162 | PARTIAL | 1.05 | 0.1281 | withheld | 905.2 | 0.76 |
| 2768 | train | step22 | **Y** | 0.343 | PARTIAL | 1.06 | 0.3606 | withheld | 730.0 | 0.47 |
| 3252 | train | step22 | **Y** | 0.389 | PARTIAL | 1.04 | 0.4121 | withheld | 771.4 | 0.22 |
| 3665 | val | step22 |  | 0.069 | HIDDEN | 0.73 | 0.0026 | withheld | 635.5 | 6.82 |
| 3891 | train | periphery |  | 0.562 | PARTIAL | 0.31 | 0.8158 | withheld | 9.8 | 1.80 |
| 4277 | val | step22 |  | 0.103 | PARTIAL | 0.86 | 0.0011 | withheld | 819.4 | 32.18 |
| 4279 | val | periphery |  | 0.730 | PARTIAL | 0.36 | 0.9211 | **CLAIMED** | 5.9 | 0.92 |
| 4378 | train | periphery |  | 0.599 | PARTIAL | 0.35 | 0.7040 | withheld | 5.8 | 0.90 |
| 4955 | train | step22 |  | 0.197 | PARTIAL | 0.56 | 0.3181 | withheld | 447.6 | 0.24 |

seed 20260901: claimed 3 / 22; named frames claimed 1 / 5

### seed 20260902

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 0.031 | HIDDEN | 0.32 | 0.0030 | withheld | 254.2 | 33.66 |
| 602 | train | step22 |  | 0.212 | PARTIAL | 0.33 | 0.7563 | withheld | 14.7 | 2.50 |
| 608 | train | step22 |  | 0.398 | PARTIAL | 0.31 | 0.9363 | **CLAIMED** | 12.2 | 2.15 |
| 883 | ood | periphery |  | 0.692 | PARTIAL | 0.39 | 0.9999 | **CLAIMED** | 5.8 | 0.83 |
| 977 | train | step22 |  | 0.136 | PARTIAL | 0.51 | 0.0462 | withheld | 716.1 | 3.70 |
| 1589 | ood | step22 | **Y** | 0.307 | PARTIAL | 0.42 | 0.9972 | **CLAIMED** | 16.0 | 2.12 |
| 1641 | train | step22 |  | 0.319 | PARTIAL | 0.33 | 0.9340 | **CLAIMED** | 11.7 | 1.95 |
| 1647 | train | periphery |  | 0.765 | PARTIAL | 0.56 | 0.9636 | **CLAIMED** | 1.9 | 0.20 |
| 1781 | train | periphery |  | 0.645 | PARTIAL | 0.31 | 0.9953 | **CLAIMED** | 7.4 | 1.30 |
| 2014 | test | step22 | **Y** | 0.039 | HIDDEN | 0.33 | 0.0325 | withheld | 211.9 | 5.62 |
| 2292 | train | step22 |  | 0.343 | PARTIAL | 0.52 | 0.2305 | withheld | 404.0 | 0.29 |
| 2294 | train | step22 |  | 0.148 | PARTIAL | 0.29 | 0.3637 | withheld | 17.0 | 3.13 |
| 2362 | train | periphery |  | 0.494 | PARTIAL | 0.30 | 0.9466 | **CLAIMED** | 8.5 | 1.58 |
| 2763 | train | step22 | **Y** | 0.162 | PARTIAL | 1.05 | 0.1423 | withheld | 40.0 | 1.98 |
| 2768 | train | step22 | **Y** | 0.343 | PARTIAL | 1.06 | 0.7767 | withheld | 12.2 | 0.65 |
| 3252 | train | step22 | **Y** | 0.389 | PARTIAL | 1.04 | 0.7552 | withheld | 19.3 | 0.95 |
| 3665 | val | step22 |  | 0.069 | HIDDEN | 0.73 | 0.0000 | withheld | 619.2 | 4.73 |
| 3891 | train | periphery |  | 0.562 | PARTIAL | 0.31 | 0.9882 | **CLAIMED** | 5.3 | 0.97 |
| 4277 | val | step22 |  | 0.103 | PARTIAL | 0.86 | 0.0005 | withheld | 825.5 | 44.31 |
| 4279 | val | periphery |  | 0.730 | PARTIAL | 0.36 | 0.9918 | **CLAIMED** | 5.4 | 0.85 |
| 4378 | train | periphery |  | 0.599 | PARTIAL | 0.35 | 0.9504 | **CLAIMED** | 6.2 | 0.99 |
| 4955 | train | step22 |  | 0.197 | PARTIAL | 0.56 | 0.1192 | withheld | 449.2 | 0.46 |

seed 20260902: claimed 10 / 22; named frames claimed 1 / 5

### seed 20260903

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 0.031 | HIDDEN | 0.32 | 0.0061 | withheld | 1980.2 | 17.30 |
| 602 | train | step22 |  | 0.212 | PARTIAL | 0.33 | 0.6878 | withheld | 18.0 | 2.99 |
| 608 | train | step22 |  | 0.398 | PARTIAL | 0.31 | 0.8610 | withheld | 13.8 | 2.40 |
| 883 | ood | periphery |  | 0.692 | PARTIAL | 0.39 | 0.9998 | **CLAIMED** | 6.7 | 0.98 |
| 977 | train | step22 |  | 0.136 | PARTIAL | 0.51 | 0.1087 | withheld | 687.7 | 3.62 |
| 1589 | ood | step22 | **Y** | 0.307 | PARTIAL | 0.42 | 0.9992 | **CLAIMED** | 16.6 | 2.20 |
| 1641 | train | step22 |  | 0.319 | PARTIAL | 0.33 | 0.9403 | **CLAIMED** | 15.3 | 2.53 |
| 1647 | train | periphery |  | 0.765 | PARTIAL | 0.56 | 0.9572 | **CLAIMED** | 4.5 | 0.46 |
| 1781 | train | periphery |  | 0.645 | PARTIAL | 0.31 | 0.9913 | **CLAIMED** | 8.0 | 1.39 |
| 2014 | test | step22 | **Y** | 0.039 | HIDDEN | 0.33 | 0.0023 | withheld | 499.4 | 12.10 |
| 2292 | train | step22 |  | 0.343 | PARTIAL | 0.52 | 0.3815 | withheld | 8.8 | 0.94 |
| 2294 | train | step22 |  | 0.148 | PARTIAL | 0.29 | 0.4819 | withheld | 19.1 | 3.44 |
| 2362 | train | periphery |  | 0.494 | PARTIAL | 0.30 | 0.7325 | withheld | 8.9 | 1.66 |
| 2763 | train | step22 | **Y** | 0.162 | PARTIAL | 1.05 | 0.2046 | withheld | 58.6 | 1.79 |
| 2768 | train | step22 | **Y** | 0.343 | PARTIAL | 1.06 | 0.7531 | withheld | 23.3 | 1.24 |
| 3252 | train | step22 | **Y** | 0.389 | PARTIAL | 1.04 | 0.4894 | withheld | 21.5 | 1.10 |
| 3665 | val | step22 |  | 0.069 | HIDDEN | 0.73 | 0.0006 | withheld | 181.3 | 11.79 |
| 3891 | train | periphery |  | 0.562 | PARTIAL | 0.31 | 0.8621 | withheld | 13.5 | 2.42 |
| 4277 | val | step22 |  | 0.103 | PARTIAL | 0.86 | 0.0022 | withheld | 818.3 | 30.00 |
| 4279 | val | periphery |  | 0.730 | PARTIAL | 0.36 | 0.9762 | **CLAIMED** | 6.4 | 1.02 |
| 4378 | train | periphery |  | 0.599 | PARTIAL | 0.35 | 0.9148 | **CLAIMED** | 9.1 | 1.46 |
| 4955 | train | step22 |  | 0.197 | PARTIAL | 0.56 | 0.1969 | withheld | 438.4 | 1.44 |

seed 20260903: claimed 7 / 22; named frames claimed 1 / 5

### CLEAR test error by range bin (median / p95 mm)

| seed | set | [0.25,0.5) | [0.5,0.75) | [0.75,1.0) | [1.0,2.6) | < 1.0 m | aggregate |
|---|---|---|---|---|---|---|---|
| 20260901 | C | 1.45/2.91 (n=133) | 2.35/5.23 (n=80) | 3.87/7.15 (n=44) | 4.09/6.44 (n=23) | 1.83/5.30 | 1.96/5.67 |
| 20260902 | C | 0.95/1.87 (n=133) | 1.44/2.52 (n=80) | 1.90/5.05 (n=44) | 2.72/3.92 (n=23) | 1.21/2.93 | 1.30/3.45 |
| 20260903 | C | 1.27/2.82 (n=133) | 2.13/5.14 (n=80) | 3.53/6.67 (n=44) | 4.79/10.63 (n=23) | 1.71/5.56 | 1.81/6.57 |

## Gc3 -- bearing claim (report-only; the searcher-side bar is not yet set)

Of frames with c_hat >= 0.15, fraction with bearing error <= 5.0 deg.

| seed | scope | n | frac <= 5 deg |
|---|---|---|---|
| 20260901 | near | 308 | 1.0000 |
| 20260901 | aggregate | 336 | 1.0000 |
| 20260902 | near | 308 | 1.0000 |
| 20260902 | aggregate | 337 | 1.0000 |
| 20260903 | near | 308 | 1.0000 |
| 20260903 | aggregate | 337 | 1.0000 |

### T_bearing curve (< 1.0 m test)

| seed | T=0.05 | T=0.1 | T=0.15 | T=0.25 | T=0.5 | T=0.75 | T=0.9 |
|---|---|---|---|---|---|---|---|
| 20260901 | 0.997 (n=309) | 1.000 (n=308) | 1.000 (n=308) | 1.000 (n=304) | 1.000 (n=290) | 1.000 (n=267) | 1.000 (n=256) |
| 20260902 | 1.000 (n=309) | 1.000 (n=308) | 1.000 (n=308) | 1.000 (n=303) | 1.000 (n=293) | 1.000 (n=266) | 1.000 (n=253) |
| 20260903 | 1.000 (n=308) | 1.000 (n=308) | 1.000 (n=308) | 1.000 (n=303) | 1.000 (n=290) | 1.000 (n=271) | 1.000 (n=255) |

## Precision / recall over T_range (< 1.0 m test); precision = 3-D error <= 10 mm, recall = fraction of true-CLEAR frames claimed

| seed | T=0.5 | T=0.6 | T=0.7 | T=0.8 | T=0.85 | T=0.9 | T=0.95 | T=0.99 |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 0.938 / 1.00 | 0.954 / 1.00 | 0.978 / 0.99 | 0.989 / 0.99 | 0.992 / 0.99 | 0.996 / 0.99 | 1.000 / 0.99 | 1.000 / 0.98 |
| 20260902 | 0.945 / 1.00 | 0.986 / 1.00 | 0.993 / 0.99 | 0.996 / 0.99 | 0.996 / 0.99 | 0.996 / 0.98 | 0.996 / 0.98 | 1.000 / 0.98 |
| 20260903 | 0.962 / 1.00 | 0.979 / 1.00 | 0.989 / 1.00 | 0.996 / 0.99 | 0.996 / 0.99 | 0.996 / 0.99 | 0.996 / 0.98 | 1.000 / 0.98 |

## No-target state at T_none = 0.10, and the section 4.7 metric-5 safety number

| seed | scope | predicted-none n | precision (truly HIDDEN) | recall on HIDDEN | false-high-conf on HIDDEN (bar <= 0.01) |
|---|---|---|---|---|---|
| 20260901 | near | 95 | 0.9895 | 1.0000 | **0.0000** |
| 20260901 | aggregate | 124 | 0.9758 | 1.0000 | **0.0000** |
| 20260902 | near | 95 | 0.9895 | 1.0000 | **0.0000** |
| 20260902 | aggregate | 123 | 0.9837 | 1.0000 | **0.0000** |
| 20260903 | near | 95 | 0.9895 | 1.0000 | **0.0000** |
| 20260903 | aggregate | 123 | 0.9837 | 1.0000 | **0.0000** |

## Mean c_hat per regime (< 1.0 m test / aggregate)

| seed | CLEAR | PARTIAL | HIDDEN |
|---|---|---|---|
| 20260901 | 0.996 / 0.996 | 0.567 / 0.538 | 0.001 / 0.001 |
| 20260902 | 0.996 / 0.997 | 0.565 / 0.543 | 0.001 / 0.001 |
| 20260903 | 0.996 / 0.997 | 0.571 / 0.550 | 0.001 / 0.001 |

## PARTIAL bearing by vf bin, Phase C beside step 0 (test split)

| seed | vf [0.00,0.25) | vf [0.25,0.50) | vf [0.50,0.75) | vf [0.75,0.90) |
|---|---|---|---|---|
| 20260901 | 1.17/8.64 (n=11) | 0.95/2.34 (n=16) | 0.80/1.51 (n=23) | 0.51/1.19 (n=9) |
| 20260902 | 1.08/3.63 (n=11) | 0.85/1.86 (n=16) | 0.50/0.95 (n=23) | 0.35/0.77 (n=9) |
| 20260903 | 1.39/4.17 (n=11) | 0.99/1.93 (n=16) | 0.69/1.52 (n=23) | 0.35/0.82 (n=9) |

## OOD ratio (CLEAR median, ood / test) -- section 4.6 trigger is > 2x

| seed | < 1.0 m | aggregate |
|---|---|---|
| 20260901 | 1.198 | 1.161 |
| 20260902 | 1.044 | 1.031 |
| 20260903 | 1.216 | 1.182 |

## Best-gate step (context only; ALSO val-selected, never test)

| seed | val-selected step | best-gate step | Gc1 at best-gate step (< 1.0 m test) |
|---|---|---|---|
| 20260901 | 6000 | 3750 | 0.9921 on 253 claims |
| 20260902 | 4750 | 4500 | 1.0000 on 253 claims |
| 20260903 | 5500 | 2250 | 1.0000 on 252 claims |

## Wall-clock

| run | phase | wall s | ms/step |
|---|---|---|---|
| 20260901 | c | 311 | 49.1 |
| 20260902 | c | 312 | 49.2 |
| 20260903 | c | 309 | 48.9 |
