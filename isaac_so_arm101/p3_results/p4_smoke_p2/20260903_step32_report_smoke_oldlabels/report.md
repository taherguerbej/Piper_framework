# P4 Phase C -- gates at the val-selected step (best VAL CLEAR 3-D median)

Gates judged on the **< 1.0 m** test population; aggregate is context. T_range 0.9, T_none 0.1, T_bearing 0.15, none tuned here.

## Gc1 -- precision of the range claim (PASS >= 0.98), < 1.0 m test population

| seed | sel. step | claims | prec @10 mm | verdict | false @10 mm | of which CLEAR / PARTIAL / HIDDEN | prec @20 mm | recall (true CLEAR) |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 5000 | 253 | **1.0000** | **PASS** | 0 | 0 / 0 / 0 | 1.0000 | 0.9806 |
| 20260902 | 5250 | 253 | **1.0000** | **PASS** | 0 | 0 / 0 / 0 | 1.0000 | 0.9806 |
| 20260903 | 4500 | 253 | **0.9960** | **PASS** | 1 | 1 / 0 / 0 | 1.0000 | 0.9806 |

Pre-registered ceiling under a PERFECT confidence oracle: **0.988-0.992** (STEP22 section 2.3), spent by the position head's tail. Observed Gc1 min/max **0.9960 / 1.0000**.

**Aggregate (context, all ranges):**

| seed | claims | prec @10 mm | false @10 mm | CLEAR / PARTIAL / HIDDEN | prec @20 mm |
|---|---|---|---|---|---|
| 20260901 | 276 | 1.0000 | 0 | 0 / 0 / 0 | 1.0000 |
| 20260902 | 276 | 1.0000 | 0 | 0 / 0 / 0 | 1.0000 |
| 20260903 | 276 | 0.9964 | 1 | 1 / 0 / 0 | 1.0000 |

## Gc2 -- no CLEAR regression, < 1.0 m test CLEAR

Reference (Phase B head (b), STEP22 section 2.2): median [1.47, 1.54, 1.63], p95 [5.11, 5.26, 5.71].
Trigger = NON-OVERLAPPING RANGES IN THE WORSE DIRECTION. Anything short of that is *within noise, reported*.

| run set | median mm (3 runs) | p95 mm (3 runs) | median non-overlap worse? | p95 non-overlap worse? |
|---|---|---|---|---|
| Phase B (reference) | [1.47, 1.54, 1.63] | [5.11, 5.26, 5.71] | -- | -- |
| Phase C (+HIDDEN +L_conf) | [1.81, 1.21, 1.21] | [4.61, 4.08, 4.14] | **no** | **no** |

**Gc2 verdict vs Phase B reference: PASS -- within noise.**

## Gc2 vs the STEP23 Phase C reference (< 1.0 m test CLEAR; worse direction only)

The Phase B reference no longer applies once the labels move; this is the comparator.

| run set | median mm (per seed) | p95 mm (per seed) | n CLEAR (< 1.0 m test) |
|---|---|---|---|
| STEP23 Phase C (reference) | [1.812, 1.211, 1.213] | [4.605, 4.084, 4.143] | [258, 258, 258] |
| this run set | [1.812, 1.211, 1.213] | [4.605, 4.084, 4.143] | [258, 258, 258] |

median non-overlap worse: **False**   p95 non-overlap worse: **False**

**Gc2 verdict vs STEP23 Phase C: PASS -- within noise.**

## Gc1 leaks as k / N per regime, < 1.0 m test population, with attribution

claims = frames of that regime with c_hat >= T_range; false = claimed AND 3-D error > 10 mm. N_frames is the regime's size in the < 1.0 m test population.

| seed | N test <1m | CLEAR claims/N_frames (false) | PARTIAL claims/N_frames (false) | HIDDEN claims/N_frames (false) |
|---|---|---|---|---|
| 20260901 | 403 | 253 / 258 (0) | 0 / 52 (0) | 0 / 93 (0) |
| 20260902 | 403 | 253 / 258 (0) | 0 / 52 (0) | 0 / 93 (0) |
| 20260903 | 403 | 253 / 258 (1) | 0 / 52 (0) | 0 / 93 (0) |

Every claim that is either on a non-CLEAR frame or wrong by > 10 mm (attribution):

| seed | frame | regime | vf | err mm | c_hat | LD-1 frame? |
|---|---|---|---|---|---|---|
| 20260903 | 3714 | CLEAR | 1.000 | 12.4 | 0.9998 | no |

## LD-1 table -- all 22 frames, per seed, val-selected checkpoint

Question: with honest labels, does the head stop claiming them? `named` = STEP23 section 5 frames.

### seed 20260901

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.32 | 0.9870 | **CLAIMED** | 221.5 | 3.13 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9998 | **CLAIMED** | 15.1 | 2.49 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 14.4 | 2.52 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 0.39 | 1.0000 | **CLAIMED** | 6.0 | 0.87 |
| 977 | train | step22 |  | 1.000 | CLEAR | 0.51 | 0.9956 | **CLAIMED** | 197.0 | 1.31 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.42 | 0.9999 | **CLAIMED** | 16.8 | 2.21 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9999 | **CLAIMED** | 90.9 | 1.41 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.56 | 0.9999 | **CLAIMED** | 4.0 | 0.40 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 9.8 | 1.72 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.33 | 0.6369 | withheld | 30.8 | 4.41 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.52 | 0.9997 | **CLAIMED** | 11.3 | 1.19 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.29 | 1.0000 | **CLAIMED** | 17.8 | 3.29 |
| 2362 | train | periphery |  | 1.000 | CLEAR | 0.30 | 1.0000 | **CLAIMED** | 10.4 | 1.94 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 0.9983 | **CLAIMED** | 906.3 | 0.48 |
| 2768 | train | step22 | **Y** | 1.000 | CLEAR | 1.06 | 0.9999 | **CLAIMED** | 913.5 | 0.19 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.04 | 0.9989 | **CLAIMED** | 7.5 | 0.41 |
| 3665 | val | step22 |  | 1.000 | CLEAR | 0.73 | 0.0092 | withheld | 626.7 | 7.41 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.31 | 1.0000 | **CLAIMED** | 8.4 | 1.52 |
| 4277 | val | step22 |  | 1.000 | CLEAR | 0.86 | 0.0000 | withheld | 817.7 | 28.49 |
| 4279 | val | periphery |  | 1.000 | CLEAR | 0.36 | 1.0000 | **CLAIMED** | 5.1 | 0.80 |
| 4378 | train | periphery |  | 1.000 | CLEAR | 0.35 | 1.0000 | **CLAIMED** | 6.4 | 1.00 |
| 4955 | train | step22 |  | 1.000 | CLEAR | 0.56 | 0.9916 | **CLAIMED** | 439.5 | 1.22 |

seed 20260901: claimed 19 / 22; named frames claimed 4 / 5

### seed 20260902

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.32 | 0.0706 | withheld | 227.6 | 1.05 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9993 | **CLAIMED** | 14.5 | 2.43 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 13.4 | 2.38 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 0.39 | 0.9999 | **CLAIMED** | 6.0 | 0.85 |
| 977 | train | step22 |  | 1.000 | CLEAR | 0.51 | 0.5602 | withheld | 173.7 | 1.66 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.42 | 0.9999 | **CLAIMED** | 15.8 | 2.04 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9998 | **CLAIMED** | 13.4 | 2.18 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.56 | 0.9998 | **CLAIMED** | 2.2 | 0.22 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 7.9 | 1.37 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.33 | 0.0412 | withheld | 236.6 | 32.72 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.52 | 0.9984 | **CLAIMED** | 11.6 | 1.22 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.29 | 0.9997 | **CLAIMED** | 15.9 | 2.91 |
| 2362 | train | periphery |  | 1.000 | CLEAR | 0.30 | 0.9998 | **CLAIMED** | 9.1 | 1.69 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 0.9476 | **CLAIMED** | 903.8 | 0.76 |
| 2768 | train | step22 | **Y** | 1.000 | CLEAR | 1.06 | 0.9962 | **CLAIMED** | 913.4 | 0.56 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.04 | 0.9965 | **CLAIMED** | 777.3 | 0.19 |
| 3665 | val | step22 |  | 1.000 | CLEAR | 0.73 | 0.0156 | withheld | 126.6 | 9.26 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 8.6 | 1.55 |
| 4277 | val | step22 |  | 1.000 | CLEAR | 0.86 | 0.0001 | withheld | 814.8 | 23.69 |
| 4279 | val | periphery |  | 1.000 | CLEAR | 0.36 | 0.9999 | **CLAIMED** | 5.3 | 0.84 |
| 4378 | train | periphery |  | 1.000 | CLEAR | 0.35 | 0.9999 | **CLAIMED** | 8.2 | 1.31 |
| 4955 | train | step22 |  | 1.000 | CLEAR | 0.56 | 0.9693 | **CLAIMED** | 444.8 | 1.06 |

seed 20260902: claimed 17 / 22; named frames claimed 4 / 5

### seed 20260903

| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 393 | train | step22 |  | 1.000 | CLEAR | 0.32 | 0.6530 | withheld | 223.0 | 2.79 |
| 602 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9998 | **CLAIMED** | 16.8 | 2.82 |
| 608 | train | step22 |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 13.0 | 2.30 |
| 883 | ood | periphery |  | 1.000 | CLEAR | 0.39 | 0.9999 | **CLAIMED** | 5.3 | 0.77 |
| 977 | train | step22 |  | 1.000 | CLEAR | 0.51 | 0.7861 | withheld | 222.7 | 2.87 |
| 1589 | ood | step22 | **Y** | 1.000 | CLEAR | 0.42 | 0.9999 | **CLAIMED** | 17.0 | 2.19 |
| 1641 | train | step22 |  | 1.000 | CLEAR | 0.33 | 0.9999 | **CLAIMED** | 14.5 | 2.40 |
| 1647 | train | periphery |  | 1.000 | CLEAR | 0.56 | 0.9999 | **CLAIMED** | 5.0 | 0.51 |
| 1781 | train | periphery |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 7.7 | 1.34 |
| 2014 | test | step22 | **Y** | 1.000 | CLEAR | 0.33 | 0.0340 | withheld | 233.5 | 29.97 |
| 2292 | train | step22 |  | 1.000 | CLEAR | 0.52 | 0.9980 | **CLAIMED** | 10.8 | 1.15 |
| 2294 | train | step22 |  | 1.000 | CLEAR | 0.29 | 0.9993 | **CLAIMED** | 17.5 | 3.21 |
| 2362 | train | periphery |  | 1.000 | CLEAR | 0.30 | 0.9998 | **CLAIMED** | 10.0 | 1.88 |
| 2763 | train | step22 | **Y** | 1.000 | CLEAR | 1.05 | 0.9236 | **CLAIMED** | 905.6 | 0.60 |
| 2768 | train | step22 | **Y** | 1.000 | CLEAR | 1.06 | 0.9967 | **CLAIMED** | 729.3 | 0.41 |
| 3252 | train | step22 | **Y** | 1.000 | CLEAR | 1.04 | 0.9703 | **CLAIMED** | 14.5 | 0.73 |
| 3665 | val | step22 |  | 1.000 | CLEAR | 0.73 | 0.0164 | withheld | 211.7 | 14.51 |
| 3891 | train | periphery |  | 1.000 | CLEAR | 0.31 | 0.9999 | **CLAIMED** | 7.9 | 1.46 |
| 4277 | val | step22 |  | 1.000 | CLEAR | 0.86 | 0.0308 | withheld | 804.3 | 23.85 |
| 4279 | val | periphery |  | 1.000 | CLEAR | 0.36 | 0.9999 | **CLAIMED** | 5.8 | 0.90 |
| 4378 | train | periphery |  | 1.000 | CLEAR | 0.35 | 0.9999 | **CLAIMED** | 6.6 | 1.06 |
| 4955 | train | step22 |  | 1.000 | CLEAR | 0.56 | 0.9018 | **CLAIMED** | 447.8 | 0.25 |

seed 20260903: claimed 17 / 22; named frames claimed 4 / 5

### CLEAR test error by range bin (median / p95 mm)

| seed | set | [0.25,0.5) | [0.5,0.75) | [0.75,1.0) | [1.0,2.6) | < 1.0 m | aggregate |
|---|---|---|---|---|---|---|---|
| 20260901 | C | 1.39/2.69 (n=134) | 2.27/4.34 (n=80) | 3.29/6.78 (n=44) | 3.77/6.96 (n=23) | 1.81/4.61 | 1.99/5.05 |
| 20260902 | C | 1.03/1.84 (n=134) | 1.53/3.24 (n=80) | 2.28/5.58 (n=44) | 2.65/4.88 (n=23) | 1.21/4.08 | 1.28/4.44 |
| 20260903 | C | 0.98/1.85 (n=134) | 1.41/3.12 (n=80) | 2.56/5.42 (n=44) | 3.18/4.18 (n=23) | 1.21/4.14 | 1.33/4.18 |

## Gc3 -- bearing claim (report-only; the searcher-side bar is not yet set)

Of frames with c_hat >= 0.15, fraction with bearing error <= 5.0 deg.

| seed | scope | n | frac <= 5 deg |
|---|---|---|---|
| 20260901 | near | 309 | 1.0000 |
| 20260901 | aggregate | 337 | 1.0000 |
| 20260902 | near | 306 | 1.0000 |
| 20260902 | aggregate | 334 | 1.0000 |
| 20260903 | near | 311 | 0.9936 |
| 20260903 | aggregate | 340 | 0.9941 |

### T_bearing curve (< 1.0 m test)

| seed | T=0.05 | T=0.1 | T=0.15 | T=0.25 | T=0.5 | T=0.75 | T=0.9 |
|---|---|---|---|---|---|---|---|
| 20260901 | 0.997 (n=311) | 1.000 (n=309) | 1.000 (n=309) | 1.000 (n=304) | 1.000 (n=289) | 1.000 (n=265) | 1.000 (n=253) |
| 20260902 | 1.000 (n=308) | 1.000 (n=308) | 1.000 (n=306) | 1.000 (n=301) | 1.000 (n=280) | 1.000 (n=258) | 1.000 (n=253) |
| 20260903 | 0.981 (n=315) | 0.994 (n=311) | 0.994 (n=311) | 0.997 (n=304) | 1.000 (n=283) | 1.000 (n=257) | 1.000 (n=253) |

## Precision / recall over T_range (< 1.0 m test); precision = 3-D error <= 10 mm, recall = fraction of true-CLEAR frames claimed

| seed | T=0.5 | T=0.6 | T=0.7 | T=0.8 | T=0.85 | T=0.9 | T=0.95 | T=0.99 |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 0.955 / 1.00 | 0.979 / 1.00 | 0.985 / 0.99 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 |
| 20260902 | 0.971 / 1.00 | 0.982 / 0.99 | 0.992 / 0.99 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 | 1.000 / 0.98 |
| 20260903 | 0.943 / 1.00 | 0.970 / 0.99 | 0.989 / 0.99 | 0.992 / 0.98 | 0.996 / 0.98 | 0.996 / 0.98 | 0.996 / 0.98 | 0.996 / 0.98 |

## No-target state at T_none = 0.10, and the section 4.7 metric-5 safety number

| seed | scope | predicted-none n | precision (truly HIDDEN) | recall on HIDDEN | false-high-conf on HIDDEN (bar <= 0.01) |
|---|---|---|---|---|---|
| 20260901 | near | 94 | 0.9894 | 1.0000 | **0.0000** |
| 20260901 | aggregate | 123 | 0.9756 | 1.0000 | **0.0000** |
| 20260902 | near | 95 | 0.9789 | 1.0000 | **0.0000** |
| 20260902 | aggregate | 123 | 0.9756 | 1.0000 | **0.0000** |
| 20260903 | near | 92 | 0.9891 | 0.9785 | **0.0000** |
| 20260903 | aggregate | 120 | 0.9833 | 0.9833 | **0.0000** |

## Mean c_hat per regime (< 1.0 m test / aggregate)

| seed | CLEAR | PARTIAL | HIDDEN |
|---|---|---|---|
| 20260901 | 0.995 / 0.995 | 0.552 / 0.528 | 0.001 / 0.001 |
| 20260902 | 0.991 / 0.992 | 0.474 / 0.455 | 0.001 / 0.001 |
| 20260903 | 0.992 / 0.992 | 0.488 / 0.473 | 0.011 / 0.010 |

## PARTIAL bearing by vf bin, Phase C beside step 0 (test split)

| seed | vf [0.00,0.25) | vf [0.25,0.50) | vf [0.50,0.75) | vf [0.75,0.90) |
|---|---|---|---|---|
| 20260901 | 1.70/7.73 (n=11) | 0.89/2.41 (n=16) | 0.74/1.82 (n=23) | 0.34/0.80 (n=9) |
| 20260902 | 1.21/6.40 (n=11) | 0.59/1.20 (n=16) | 0.52/0.96 (n=23) | 0.42/0.70 (n=9) |
| 20260903 | 1.50/1.91 (n=11) | 1.25/1.93 (n=16) | 0.82/1.38 (n=23) | 0.65/0.87 (n=9) |

## OOD ratio (CLEAR median, ood / test) -- section 4.6 trigger is > 2x

| seed | < 1.0 m | aggregate |
|---|---|---|
| 20260901 | 1.109 | 1.054 |
| 20260902 | 1.154 | 1.144 |
| 20260903 | 1.109 | 1.082 |

## Best-gate step (context only; ALSO val-selected, never test)

| seed | val-selected step | best-gate step | Gc1 at best-gate step (< 1.0 m test) |
|---|---|---|---|
| 20260901 | 5000 | 6000 | 1.0000 on 256 claims |
| 20260902 | 5250 | 4500 | 0.9961 on 254 claims |
| 20260903 | 4500 | 2500 | 0.9881 on 253 claims |

## Wall-clock

| run | phase | wall s | ms/step |
|---|---|---|---|
| 20260901 | c | 316 | 49.8 |
| 20260902 | c | 315 | 49.7 |
| 20260903 | c | 313 | 49.5 |
