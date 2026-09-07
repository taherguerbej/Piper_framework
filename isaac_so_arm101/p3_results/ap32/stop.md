### AP-3.2 (STEP56) — the stop fix, 3 arms × 3 seeds, joint hold + hysteresis, REST, A = 0.30, K = 3

| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall after true exit (≥ 0.90) | stops-at-truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm | never | CLEAR vf_hat med (±0.036 of 1) | % ≥ 0.90 | corr(n_fp, n_red) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm 1  LIVE, stop on LIVE frames (incumbent) | **0.178** (13/73) | 0.077 | **0.294** (10/34) | 18 | **0.750** (10) | **0.652** (46) | 2.07 / **3.75** | 0.000 | 26 | **0.990** | 0.962 | 0.468 |
| arm 2  LIVE, stop on CLAIM frames (the gate) | **0.042** (3/72) | 0.051 | **0.030** (1/33) | 12 | **0.744** (10) | **0.756** (41) | 2.10 / **4.38** | 0.024 | 31 | **0.990** | 0.964 | 0.462 |
| arm 3  (b) per-frame law + CLAIM gate | **0.110** (8/73) | 0.026 | **0.206** (7/34) | 15 | **0.689** (11) | **0.622** (37) | 2.55 / **4.98** | 0.000 | 35 | **0.981** | 0.957 | 0.537 |

Pre-registered predictions for arm 2 (STEP56 §2): false stops 0.056 (A/A ±0.028), not-trusted 0.062, recall 0.929.

**arm 2  LIVE, stop on CLAIM frames (the gate): FAIL on recall>=0.90, gt20==0**
**arm 3  (b) per-frame law + CLAIM gate: FAIL on false<0.05, not<0.10, recall>=0.90, truly_clear>=0.75**
