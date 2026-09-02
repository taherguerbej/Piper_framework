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
| control (+HIDDEN frames) | [1.34, 1.43, 1.53] | [5.01, 4.64, 5.35] | **no** | **no** |
| Phase C (+HIDDEN +L_conf) | [1.81, 1.21, 1.21] | [4.61, 4.08, 4.14] | **no** | **no** |

**Gc2 verdict: PASS -- within noise.**

One-axis attribution, Phase C vs the control (isolating L_conf): median non-overlap worse = False, p95 = False.

### CLEAR test error by range bin (median / p95 mm)

| seed | set | [0.25,0.5) | [0.5,0.75) | [0.75,1.0) | [1.0,2.6) | < 1.0 m | aggregate |
|---|---|---|---|---|---|---|---|
| 20260901 | C | 1.39/2.69 (n=134) | 2.27/4.34 (n=80) | 3.29/6.78 (n=44) | 3.77/6.96 (n=23) | 1.81/4.61 | 1.99/5.05 |
| 20260902 | C | 1.03/1.84 (n=134) | 1.53/3.24 (n=80) | 2.28/5.58 (n=44) | 2.65/4.88 (n=23) | 1.21/4.08 | 1.28/4.44 |
| 20260903 | C | 0.98/1.85 (n=134) | 1.41/3.12 (n=80) | 2.56/5.42 (n=44) | 3.18/4.18 (n=23) | 1.21/4.14 | 1.33/4.18 |
| 20260901 | ctl | 1.05/1.95 (n=134) | 1.57/3.67 (n=80) | 2.92/6.44 (n=44) | 4.08/7.96 (n=23) | 1.34/5.01 | 1.40/5.39 |
| 20260902 | ctl | 1.17/2.55 (n=134) | 1.85/4.44 (n=80) | 2.90/6.11 (n=44) | 4.31/9.14 (n=23) | 1.43/4.64 | 1.57/5.16 |
| 20260903 | ctl | 1.18/2.18 (n=134) | 2.01/4.18 (n=80) | 3.41/6.69 (n=44) | 2.99/8.88 (n=23) | 1.53/5.35 | 1.60/5.63 |

## One-axis control -- HIDDEN frames in the batch stream, L_conf NOT trained

| seed | sel. step | < 1.0 m CLEAR med/p95 | aggregate CLEAR med/p95 | L_conf (monitored, untrained) |
|---|---|---|---|---|
| 20260901 | 6000 (binding) | 1.34 / 5.01 | 1.40 / 5.39 | 0.6786 |
| 20260902 | 3250 | 1.43 / 4.64 | 1.57 / 5.16 | 0.7026 |
| 20260903 | 5250 | 1.53 / 5.35 | 1.60 / 5.63 | 0.6841 |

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
| 20260901 | control | 318 | 50.2 |
| 20260902 | control | 324 | 51.3 |
| 20260903 | control | 312 | 49.3 |
