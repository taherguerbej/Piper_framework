### (b) Table 1 — `vf_hat` against the true `vf`, by vf bin (memory, 3 seeds)

All LIVE frames of the reference row (134471 of 138240, 0.973); the driving subset is reported beside each bin, because a true_vf stop ends the drive at CLEAR and would leave the top bin empty. The quantum is one footprint pixel, 1/n_fp — a bin whose quantum exceeds the 0.05 bar is reported, not failed.

| true vf bin | n frames (driving) | footprint px med | quantum (1 px) | \|vf_hat − vf\| med | p90 | vf_hat > 1 | range err med (mm) | bar 0.05 |
|---|---|---|---|---|---|---|---|---|
| [0.1, 0.5) | 5273 (4567) | 88 | 0.011 | 0.087 | 0.872 | 0.147 | 5.3 | FAIL |
| [0.5, 0.7) | 3979 (3242) | 120 | 0.008 | 0.044 | 0.125 | 0.052 | 1.5 | PASS |
| [0.7, 0.9) | 11500 (7680) | 118 | 0.008 | 0.046 | 0.171 | 0.036 | 1.1 | PASS |
| [0.9, 1.01) | 113472 (40) | 116 | 0.009 | 0.028 | 0.087 | 0.522 | 1.0 | PASS |

On PARTIAL frames, `vf_hat` is off by more than 0.10 on 0.255 of them; the student's range error there is 3.5 mm against 1.3 mm where `vf_hat` is good — the denominator `n_fp(r_hat)` inherits the range error exactly where the signal is needed.

**False stops** (`vf_hat >= 0.9` held 10 while the true vf is under 0.85): 13 of 72 PARTIAL-start envs = **0.181** (bar < 0.02 → FAIL). Recall after a true exit 0.976, delay med 13 steps.

### (b) the rollout — one axis, the stop

| stop rule | PARTIAL starts | stopped | of stops, truly CLEAR | vf at the stop med | TRUE success | latch of stops | latch err med / p90 (mm) | > 20 mm | latch delay med | never stopped | horizon latch err med / p90 (mm) | > 20 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vf_hat | 72 | 0.653 | 0.630 | 0.90 | 0.297 | 0.872 | 2.22 / 4.79 | 0.000 | 9 | 25 | 5.81 / 7.40 | 0.000 |
| claim | 73 | 0.918 | 0.031 | 0.74 | 0.210 | 0.925 | 5.98 / 9.26 | 0.000 | 9 | 6 | nan / nan | nan |
| true_vf | 72 | 0.583 | 0.944 | 0.90 | 0.311 | 0.976 | 2.29 / 4.79 | 0.000 | 9 | 30 | 6.10 / 8.00 | 0.000 |

Comparators: STEP49 B4, CLEAR view 1.60 / 2.06 mm, > 20 mm 0.00; STEP51 §3, claim stop (would-be) 6.00 / 11.40 mm, > 20 mm 0.05.

Self-check — the offline latch replay against the adapter's own online latch, measured from the stop: 1039 envs over 9 cells, 0 disagreements (PASS).

**(p)**: rows meeting the ≤ 20 mm p90 latch bar: vf_hat, claim, true_vf. The false-stop bar is Table 1's, above.
