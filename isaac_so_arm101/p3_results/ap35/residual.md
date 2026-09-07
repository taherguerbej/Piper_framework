### AP-3.5 (STEP59) — where the stop residual actually lives

72 PARTIAL starts, 3 seeds, deployable planner row under (p). Offline; no GPU.

**Structural fact first.** The TRUE exit is a SINGLE frame at analytic vf >= 0.90 (`ap1_osc.py:828`), and success is scored on it. An env that ever reaches true CLEAR is already a success whether or not the stop fires; a stop that never fires does not truncate anything. **The stop can only cost success by firing EARLY.**

| | envs | success | fail |
|---|---|---|---|
| stopped | 42 | 35 | **7** |
| never stopped | 30 | 4 | 26 |
| total | 72 | 39 (0.542) | |

### 1. The never-stopped population (n = 30)

| class | definition | envs |
|---|---|---|
| **N1** | true vf never reached 0.90 — the drive never got there | **26** |
| **N2** | true vf >= 0.90 for >= 10 consecutive, stop silent | **4** |
| **N3** | reached 0.90 but never for 10 consecutive | **0** |

N2 envs already succeeded: 4 of 4. They are a DETECTION failure (no latch), not a success failure.

### 2. N2 conjunct attribution (first failing conjunct, per step, over the qualifying window)

| conjunct | steps | envs (dominant) |
|---|---|---|
| (i) claim: c_hat < T_RANGE | 103 | 1 |
| (ii) vf_hat < 0.90 (under-read) | 68 | 1 |
| (iii) vf_hat > 1.036 (upper gate) | 154 | 2 |
| (iv) held, but < 10 consecutive | 62 | 0 |

**(ii) under-read distribution** (68 frames): vf_hat median 0.830, p10 0.762, max 0.895 — i.e. 0.070 under the bar at the median. n_red median 75, n_fp median 90.

### 3. The stops that fired, but NOT at truly CLEAR (n = 8)

Of these, **7 fired inside the 300-step drive and truncated it**; 1 fired during the post-stop window (step >= 300) and could not truncate anything.

| seed | env | stop | trunc | true vf @stop | vf_hat med | n_red | n_fp | n_fp implied by truth | r_hat/r_true | success |
|---|---|---|---|---|---|---|---|---|---|---|
| 12346 | 103 | 128 | yes | 0.755 | 0.957 | 66 | 70 | 89 | 1.003 | **no** |
| 12345 | 107 | 162 | yes | 0.800 | 0.919 | 104 | 113 | 132 | 1.004 | **no** |
| 12346 | 30 | 259 | yes | 0.877 | 0.934 | 92 | 98 | 108 | 1.000 | yes |
| 12347 | 51 | 143 | yes | 0.881 | 0.980 | 98 | 100 | 113 | 1.004 | **no** |
| 12345 | 94 | 348 | no | 0.881 | 0.961 | 102 | 106 | 117 | 1.001 | **no** |
| 12347 | 44 | 267 | yes | 0.888 | 0.929 | 252 | 274 | 287 | 1.003 | **no** |
| 12346 | 106 | 33 | yes | 0.889 | 0.980 | 73 | 75 | 82 | 1.002 | **no** |
| 12347 | 83 | 48 | yes | 0.889 | 0.929 | 92 | 99 | 104 | 1.004 | yes |

**Why vf_hat over-reads — the numerator/denominator split.** `vf_hat = n_red / n_fp_hat`, and `n_fp_hat` is the label rule's footprint for a sphere at the CLAIMED point. The numerator is the same red-pixel count the label's own visible count uses, so the truth implies a footprint of `n_red / true_vf`. Comparing that with `n_fp_hat`:

* implied true footprint / n_fp_hat, median **1.101x** — the denominator is too SMALL by that factor, which is exactly the over-read;
* claimed range r_hat/r_true, median **1.003** → footprint inflation from range alone `(r_hat/r_true)^2` = **1.006x**.

Range explains 5.6% of the gap. **The over-read is in the FOOTPRINT MODEL, not in the claimed range** — `vf_perenv` assumes a sphere of radius R_T at the claimed point, and the residual is the difference between that and what the label actually counts. The claimed point is good (point error 1.6-7.9 mm).

### 4. The recoverable ceiling

| counterfactual | raw | of reachable | buys |
|---|---|---|---|
| measured deployable | 0.542 | 0.628 | — |
| every N2 env stops at its first qualifying window | 0.542 | 0.628 | **+0.000** |
| **upper bound**: no stop truncates — all 5 truncated failures recovered | 0.611 | 0.709 | **+0.069** |
| **empirical**: the privileged row, same driver, a stop that never truncates early | 0.603 | 0.699 | **+0.061** |

The upper bound assumes every truncated failure WOULD have reached CLEAR given the rest of its budget; it is a bound, not an estimate. The privileged planner row is the empirical answer to the same counterfactual — same driver, same scene, a stop that by construction never fires before the true exit — and it lands at +0.061 raw.
