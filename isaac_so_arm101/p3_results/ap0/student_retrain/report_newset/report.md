# P4 Phase C -- gates at the val-selected step (best VAL CLEAR 3-D median)

Gates judged on the **< 1.0 m** test population; aggregate is context. T_range 0.9, T_none 0.1, T_bearing 0.15, none tuned here.

## Gc1 -- precision of the range claim (PASS >= 0.98), < 1.0 m test population

| seed | sel. step | claims | prec @10 mm | verdict | false @10 mm | of which CLEAR / PARTIAL / HIDDEN | prec @20 mm | recall (true CLEAR) |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 4750 | 310 | **0.9903** | **PASS** | 3 | 1 / 2 / 0 | 1.0000 | 1.0000 |
| 20260902 | 4750 | 297 | **0.9832** | **PASS** | 5 | 2 / 3 / 0 | 1.0000 | 0.9761 |
| 20260903 | 6000 (binding) | 301 | **0.9801** | **PASS** | 6 | 3 / 3 / 0 | 1.0000 | 0.9863 |

Pre-registered ceiling under a PERFECT confidence oracle: **0.988-0.992** (STEP22 section 2.3), spent by the position head's tail. Observed Gc1 min/max **0.9801 / 0.9903**.

**Aggregate (context, all ranges):**

| seed | claims | prec @10 mm | false @10 mm | CLEAR / PARTIAL / HIDDEN | prec @20 mm |
|---|---|---|---|---|---|
| 20260901 | 329 | 0.9909 | 3 | 1 / 2 / 0 | 1.0000 |
| 20260902 | 315 | 0.9841 | 5 | 2 / 3 / 0 | 1.0000 |
| 20260903 | 320 | 0.9750 | 8 | 5 / 3 / 0 | 1.0000 |

## Gc2 -- no CLEAR regression, < 1.0 m test CLEAR

Reference (Phase B head (b), STEP22 section 2.2): median [1.47, 1.54, 1.63], p95 [5.11, 5.26, 5.71].
Trigger = NON-OVERLAPPING RANGES IN THE WORSE DIRECTION. Anything short of that is *within noise, reported*.

| run set | median mm (3 runs) | p95 mm (3 runs) | median non-overlap worse? | p95 non-overlap worse? |
|---|---|---|---|---|
| Phase B (reference) | [1.47, 1.54, 1.63] | [5.11, 5.26, 5.71] | -- | -- |
| Phase C (+HIDDEN +L_conf) | [2.17, 2.4, 2.2] | [6.52, 6.22, 7.11] | **YES -> INVESTIGATE** | **YES -> INVESTIGATE** |

**Gc2 verdict vs Phase B reference: FIRES.**

## Gc1 leaks as k / N per regime, < 1.0 m test population, with attribution

claims = frames of that regime with c_hat >= T_range; false = claimed AND 3-D error > 10 mm. N_frames is the regime's size in the < 1.0 m test population.

| seed | N test <1m | CLEAR claims/N_frames (false) | PARTIAL claims/N_frames (false) | HIDDEN claims/N_frames (false) |
|---|---|---|---|---|
| 20260901 | 423 | 293 / 293 (1) | 17 / 65 (2) | 0 / 65 (0) |
| 20260902 | 423 | 286 / 293 (2) | 11 / 65 (3) | 0 / 65 (0) |
| 20260903 | 423 | 289 / 293 (3) | 12 / 65 (3) | 0 / 65 (0) |

Every claim that is either on a non-CLEAR frame or wrong by > 10 mm (attribution):

| seed | frame | regime | vf | err mm | c_hat | LD-1 frame? |
|---|---|---|---|---|---|---|
| 20260901 | 551 | PARTIAL | 0.899 | 4.2 | 1.0000 | no |
| 20260901 | 558 | PARTIAL | 0.710 | 10.4 | 0.9995 | no |
| 20260901 | 611 | CLEAR | 0.926 | 12.6 | 0.9901 | no |
| 20260901 | 653 | PARTIAL | 0.825 | 3.2 | 0.9985 | no |
| 20260901 | 675 | PARTIAL | 0.895 | 2.9 | 0.9919 | no |
| 20260901 | 803 | PARTIAL | 0.411 | 13.5 | 0.9775 | no |
| 20260901 | 886 | PARTIAL | 0.841 | 5.4 | 0.9944 | no |
| 20260901 | 1486 | PARTIAL | 0.704 | 5.2 | 0.9952 | no |
| 20260901 | 1650 | PARTIAL | 0.624 | 6.6 | 0.9484 | no |
| 20260901 | 1736 | PARTIAL | 0.826 | 7.5 | 0.9773 | no |
| 20260901 | 2049 | PARTIAL | 0.784 | 4.6 | 0.9730 | no |
| 20260901 | 2301 | PARTIAL | 0.821 | 5.9 | 0.9613 | no |
| 20260901 | 2724 | PARTIAL | 0.699 | 4.9 | 0.9798 | no |
| 20260901 | 3223 | PARTIAL | 0.738 | 3.6 | 0.9474 | no |
| 20260901 | 3370 | PARTIAL | 0.790 | 2.1 | 0.9994 | no |
| 20260901 | 3621 | PARTIAL | 0.775 | 7.0 | 0.9126 | no |
| 20260901 | 3624 | PARTIAL | 0.874 | 3.4 | 0.9712 | no |
| 20260901 | 5055 | PARTIAL | 0.756 | 5.1 | 0.9250 | no |
| 20260902 | 362 | CLEAR | 1.000 | 12.5 | 0.9738 | no |
| 20260902 | 551 | PARTIAL | 0.899 | 2.1 | 0.9957 | no |
| 20260902 | 558 | PARTIAL | 0.710 | 7.8 | 0.9772 | no |
| 20260902 | 653 | PARTIAL | 0.825 | 6.3 | 0.9888 | no |
| 20260902 | 675 | PARTIAL | 0.895 | 2.1 | 0.9717 | no |
| 20260902 | 803 | PARTIAL | 0.411 | 11.5 | 0.9563 | no |
| 20260902 | 886 | PARTIAL | 0.841 | 2.6 | 0.9325 | no |
| 20260902 | 1352 | PARTIAL | 0.742 | 11.6 | 0.9270 | no |
| 20260902 | 2049 | PARTIAL | 0.784 | 5.8 | 0.9041 | no |
| 20260902 | 2301 | PARTIAL | 0.821 | 10.4 | 0.9453 | no |
| 20260902 | 3223 | PARTIAL | 0.738 | 3.3 | 0.9254 | no |
| 20260902 | 3370 | PARTIAL | 0.790 | 5.6 | 0.9971 | no |
| 20260902 | 3415 | CLEAR | 1.000 | 10.1 | 0.9259 | no |
| 20260903 | 551 | PARTIAL | 0.899 | 3.8 | 0.9848 | no |
| 20260903 | 558 | PARTIAL | 0.710 | 10.8 | 0.9994 | no |
| 20260903 | 653 | PARTIAL | 0.825 | 3.9 | 0.9920 | no |
| 20260903 | 675 | PARTIAL | 0.895 | 2.2 | 0.9972 | no |
| 20260903 | 803 | PARTIAL | 0.411 | 11.2 | 0.9805 | no |
| 20260903 | 1037 | CLEAR | 1.000 | 11.7 | 0.9801 | no |
| 20260903 | 1650 | PARTIAL | 0.624 | 7.9 | 0.9538 | no |
| 20260903 | 1736 | PARTIAL | 0.826 | 17.5 | 0.9032 | no |
| 20260903 | 2049 | PARTIAL | 0.784 | 3.7 | 0.9656 | no |
| 20260903 | 2301 | PARTIAL | 0.821 | 7.7 | 0.9937 | no |
| 20260903 | 2441 | CLEAR | 1.000 | 10.3 | 0.9979 | no |
| 20260903 | 3223 | PARTIAL | 0.738 | 3.4 | 0.9431 | no |
| 20260903 | 3370 | PARTIAL | 0.790 | 3.7 | 0.9632 | no |
| 20260903 | 3498 | CLEAR | 1.000 | 10.9 | 0.9989 | no |
| 20260903 | 3624 | PARTIAL | 0.874 | 3.3 | 0.9538 | no |

## LD-1 table -- all 22 frames, per seed, val-selected checkpoint

Question: with honest labels, does the head stop claiming them? `named` = STEP23 section 5 frames.

### seed 20260901

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.36 | 1.0000 | **CLAIMED** | 0.9 | 0.14 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.71 | 0.9995 | **CLAIMED** | 1.7 | 0.13 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.68 | 1.0000 | **CLAIMED** | 2.1 | 0.17 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 1.05 | 1.0000 | **CLAIMED** | 2.9 | 0.15 |
| 977 | train | step22 |  | 0.931 | CLEAR | 0.79 | 0.9579 | **CLAIMED** | 4.4 | 0.32 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.88 | 1.0000 | **CLAIMED** | 3.6 | 0.23 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 0.6 | 0.10 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.51 | 1.0000 | **CLAIMED** | 1.5 | 0.15 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.86 | 1.0000 | **CLAIMED** | 1.5 | 0.10 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 1.0 | 0.07 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 1.3 | 0.08 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.30 | 0.9994 | **CLAIMED** | 1.5 | 0.27 |
| 2362 | train | periphery |  | 0.890 | PARTIAL | 0.43 | 0.9420 | **CLAIMED** | 3.2 | 0.43 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 0.50 | 1.0000 | **CLAIMED** | 0.5 | 0.00 |
| 2768 | train | step22 | **Y** | 0.840 | PARTIAL | 0.78 | 0.9160 | **CLAIMED** | 6.9 | 0.50 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 1.0000 | **CLAIMED** | 0.8 | 0.03 |
| 3665 | val | step22 |  | 0.000 | HIDDEN | 0.31 | 0.0099 | withheld | 82.2 | 10.38 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.85 | 1.0000 | **CLAIMED** | 2.7 | 0.18 |
| 4277 | val | step22 |  | 0.923 | CLEAR | 0.81 | 0.9257 | **CLAIMED** | 4.6 | 0.31 |
| 4279 | val | periphery |  | 0.000 | HIDDEN | 1.91 | 0.0000 | withheld | 1811.0 | 66.73 |
| 4378 | train | periphery |  | 0.995 | CLEAR | 0.35 | 0.9979 | **CLAIMED** | 2.7 | 0.42 |
| 4955 | train | step22 |  | 0.000 | HIDDEN | 0.48 | 0.0364 | withheld | 44.0 | 1.58 |

seed 20260901: claimed 19 / 22; named frames claimed 5 / 5

### seed 20260902

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.36 | 0.9998 | **CLAIMED** | 0.4 | 0.07 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.71 | 0.9989 | **CLAIMED** | 0.9 | 0.05 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.68 | 0.9981 | **CLAIMED** | 2.4 | 0.19 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 1.05 | 0.9996 | **CLAIMED** | 5.0 | 0.25 |
| 977 | train | step22 |  | 0.931 | CLEAR | 0.79 | 0.8777 | withheld | 7.7 | 0.55 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.88 | 0.9999 | **CLAIMED** | 6.0 | 0.38 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 0.4 | 0.08 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.51 | 0.9999 | **CLAIMED** | 1.2 | 0.10 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.86 | 0.9999 | **CLAIMED** | 5.4 | 0.32 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 1.5 | 0.20 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 1.3 | 0.08 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.30 | 0.9914 | **CLAIMED** | 1.2 | 0.19 |
| 2362 | train | periphery |  | 0.890 | PARTIAL | 0.43 | 0.9216 | **CLAIMED** | 2.4 | 0.31 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 0.50 | 0.9999 | **CLAIMED** | 2.0 | 0.23 |
| 2768 | train | step22 | **Y** | 0.840 | PARTIAL | 0.78 | 0.8073 | withheld | 5.5 | 0.37 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 1.0000 | **CLAIMED** | 4.3 | 0.18 |
| 3665 | val | step22 |  | 0.000 | HIDDEN | 0.31 | 0.0124 | withheld | 67.2 | 5.34 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.85 | 0.9965 | **CLAIMED** | 3.3 | 0.22 |
| 4277 | val | step22 |  | 0.923 | CLEAR | 0.81 | 0.8449 | withheld | 10.7 | 0.76 |
| 4279 | val | periphery |  | 0.000 | HIDDEN | 1.91 | 0.0000 | withheld | 1906.1 | 72.90 |
| 4378 | train | periphery |  | 0.995 | CLEAR | 0.35 | 0.9947 | **CLAIMED** | 2.4 | 0.35 |
| 4955 | train | step22 |  | 0.000 | HIDDEN | 0.48 | 0.1014 | withheld | 62.7 | 3.97 |

seed 20260902: claimed 16 / 22; named frames claimed 4 / 5

### seed 20260903

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.36 | 1.0000 | **CLAIMED** | 2.2 | 0.34 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.71 | 0.9998 | **CLAIMED** | 1.8 | 0.07 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.68 | 1.0000 | **CLAIMED** | 2.5 | 0.19 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 1.05 | 1.0000 | **CLAIMED** | 7.5 | 0.41 |
| 977 | train | step22 |  | 0.931 | CLEAR | 0.79 | 0.9303 | **CLAIMED** | 6.6 | 0.47 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.88 | 1.0000 | **CLAIMED** | 4.0 | 0.26 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 1.6 | 0.29 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.51 | 1.0000 | **CLAIMED** | 2.7 | 0.29 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.86 | 1.0000 | **CLAIMED** | 1.5 | 0.09 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 1.2 | 0.13 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 1.3 | 0.08 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.30 | 0.9913 | **CLAIMED** | 1.5 | 0.27 |
| 2362 | train | periphery |  | 0.890 | PARTIAL | 0.43 | 0.8467 | withheld | 1.9 | 0.25 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 0.50 | 1.0000 | **CLAIMED** | 1.6 | 0.17 |
| 2768 | train | step22 | **Y** | 0.840 | PARTIAL | 0.78 | 0.7194 | withheld | 3.7 | 0.24 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 1.0000 | **CLAIMED** | 4.8 | 0.26 |
| 3665 | val | step22 |  | 0.000 | HIDDEN | 0.31 | 0.0134 | withheld | 75.3 | 8.79 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.85 | 0.9998 | **CLAIMED** | 4.0 | 0.26 |
| 4277 | val | step22 |  | 0.923 | CLEAR | 0.81 | 0.8475 | withheld | 2.1 | 0.13 |
| 4279 | val | periphery |  | 0.000 | HIDDEN | 1.91 | 0.0000 | withheld | 2819.7 | 88.59 |
| 4378 | train | periphery |  | 0.995 | CLEAR | 0.35 | 0.9961 | **CLAIMED** | 2.4 | 0.39 |
| 4955 | train | step22 |  | 0.000 | HIDDEN | 0.48 | 0.0680 | withheld | 107.8 | 6.31 |

seed 20260903: claimed 16 / 22; named frames claimed 4 / 5

### CLEAR test error by range bin (median / p95 mm)

| seed | set | [0.25,0.5) | [0.5,0.75) | [0.75,1.0) | [1.0,2.6) | < 1.0 m | aggregate |
|---|---|---|---|---|---|---|---|
| 20260901 | C | 1.42/3.11 (n=127) | 2.57/5.12 (n=100) | 4.12/8.74 (n=66) | 5.25/9.25 (n=18) | 2.17/6.52 | 2.23/7.27 |
| 20260902 | C | 1.52/3.03 (n=127) | 3.01/6.19 (n=100) | 3.97/8.23 (n=66) | 5.16/7.72 (n=18) | 2.40/6.22 | 2.51/6.46 |
| 20260903 | C | 1.50/3.34 (n=127) | 2.92/6.31 (n=100) | 4.35/9.32 (n=66) | 4.54/10.89 (n=18) | 2.20/7.11 | 2.33/7.56 |

## Gc3 -- bearing claim (report-only; the searcher-side bar is not yet set)

Of frames with c_hat >= 0.15, fraction with bearing error <= 5.0 deg.

| seed | scope | n | frac <= 5 deg |
|---|---|---|---|
| 20260901 | near | 352 | 1.0000 |
| 20260901 | aggregate | 374 | 1.0000 |
| 20260902 | near | 352 | 1.0000 |
| 20260902 | aggregate | 374 | 1.0000 |
| 20260903 | near | 352 | 0.9972 |
| 20260903 | aggregate | 374 | 0.9973 |

### T_bearing curve (< 1.0 m test)

| seed | T=0.05 | T=0.1 | T=0.15 | T=0.25 | T=0.5 | T=0.75 | T=0.9 |
|---|---|---|---|---|---|---|---|
| 20260901 | 1.000 (n=354) | 1.000 (n=354) | 1.000 (n=352) | 1.000 (n=349) | 1.000 (n=337) | 1.000 (n=320) | 1.000 (n=310) |
| 20260902 | 1.000 (n=356) | 1.000 (n=352) | 1.000 (n=352) | 1.000 (n=349) | 1.000 (n=337) | 1.000 (n=313) | 1.000 (n=297) |
| 20260903 | 0.997 (n=356) | 0.997 (n=354) | 0.997 (n=352) | 1.000 (n=351) | 1.000 (n=334) | 1.000 (n=312) | 1.000 (n=301) |

## Precision / recall over T_range (< 1.0 m test); precision = 3-D error <= 10 mm, recall = fraction of true-CLEAR frames claimed

| seed | T=0.5 | T=0.6 | T=0.7 | T=0.8 | T=0.85 | T=0.9 | T=0.95 | T=0.99 |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 0.964 / 1.00 | 0.970 / 1.00 | 0.985 / 1.00 | 0.987 / 1.00 | 0.990 / 1.00 | 0.990 / 1.00 | 0.990 / 1.00 | 0.993 / 0.92 |
| 20260902 | 0.941 / 1.00 | 0.957 / 1.00 | 0.971 / 1.00 | 0.977 / 0.99 | 0.977 / 0.99 | 0.983 / 0.98 | 0.993 / 0.95 | 1.000 / 0.82 |
| 20260903 | 0.952 / 1.00 | 0.960 / 1.00 | 0.975 / 1.00 | 0.977 / 1.00 | 0.977 / 0.99 | 0.980 / 0.99 | 0.983 / 0.96 | 0.988 / 0.87 |

## No-target state at T_none = 0.10, and the section 4.7 metric-5 safety number

| seed | scope | predicted-none n | precision (truly HIDDEN) | recall on HIDDEN | false-high-conf on HIDDEN (bar <= 0.01) |
|---|---|---|---|---|---|
| 20260901 | near | 69 | 0.9275 | 0.9846 | **0.0000** |
| 20260901 | aggregate | 84 | 0.9405 | 0.9875 | **0.0000** |
| 20260902 | near | 71 | 0.9155 | 1.0000 | **0.0000** |
| 20260902 | aggregate | 86 | 0.9302 | 1.0000 | **0.0000** |
| 20260903 | near | 69 | 0.9130 | 0.9692 | **0.0000** |
| 20260903 | aggregate | 84 | 0.9286 | 0.9750 | **0.0000** |

## Mean c_hat per regime (< 1.0 m test / aggregate)

| seed | CLEAR | PARTIAL | HIDDEN |
|---|---|---|---|
| 20260901 | 0.997 / 0.997 | 0.635 / 0.638 | 0.005 / 0.004 |
| 20260902 | 0.990 / 0.989 | 0.597 / 0.600 | 0.007 / 0.006 |
| 20260903 | 0.993 / 0.993 | 0.591 / 0.596 | 0.009 / 0.008 |

## PARTIAL bearing by vf bin, Phase C beside step 0 (test split)

| seed | vf [0.00,0.25) | vf [0.25,0.50) | vf [0.50,0.75) | vf [0.75,0.90) |
|---|---|---|---|---|
| 20260901 | 2.31/8.69 (n=9) | 1.25/2.16 (n=13) | 0.71/1.86 (n=26) | 0.53/1.03 (n=21) |
| 20260902 | 2.74/5.66 (n=9) | 1.36/2.47 (n=13) | 0.64/1.38 (n=26) | 0.54/1.23 (n=21) |
| 20260903 | 1.92/11.68 (n=9) | 1.56/2.49 (n=13) | 0.74/1.29 (n=26) | 0.54/1.19 (n=21) |

## OOD ratio (CLEAR median, ood / test) -- section 4.6 trigger is > 2x

| seed | < 1.0 m | aggregate |
|---|---|---|
| 20260901 | 0.995 | 1.035 |
| 20260902 | 0.929 | 0.929 |
| 20260903 | 0.994 | 1.001 |

## Best-gate step (context only; ALSO val-selected, never test)

| seed | val-selected step | best-gate step | Gc1 at best-gate step (< 1.0 m test) |
|---|---|---|---|
| 20260901 | 4750 | 5500 | 0.9935 on 308 claims |
| 20260902 | 4750 | 4750 | 0.9832 on 297 claims |
| 20260903 | 6000 | 4000 | 0.9864 on 295 claims |

## Wall-clock

| run | phase | wall s | ms/step |
|---|---|---|---|
| 20260901 | c | 297 | 46.8 |
| 20260902 | c | 306 | 48.5 |
| 20260903 | c | 301 | 47.7 |
