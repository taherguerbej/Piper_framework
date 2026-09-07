### AP-3.1 item 2 — range-tracked vf_hat denominator vs the live one

One axis = the denominator. D4 (memory), A = 0.30 (item 1: A_max unchanged), K = 3, 128 envs, 3 seeds [12345, 12346, 12347], 300-step drive, REST anchor. Bias b = 0.9899, fitted out-of-sample on the STEP53 (b) CLEAR population (337,316 frames).

**Not bit-identical, by nature**: ap2 cells render a student in the loop and are not reproducible run-to-run (two runs of identical code differ). The measured A/A floor is EXACT on the stop columns and loose on timing; timing is quoted, never compared.

| arm | false stops (bar < 0.05) | stops-at-truly-CLEAR (bar >= 0.75) | latch med / p90 mm (p90 bar <= 5) | latch > 20 mm (bar 0) | never stopped |
|---|---|---|---|---|---|
| live (STEP53 (b)) | **0.181** (13/72) | **0.596** (47 stops) | 2.22 / **4.79** (n 41) | **0.000** | 25 (horizon med 5.81 / p90 7.40 mm, n 19) |
| TRACKED (item 2) | **0.167** (12/72) | **0.441** (34 stops) | 2.77 / **6.13** (n 33) | **0.000** | 38 (horizon med 5.46 / p90 8.00 mm, n 28) |

**False stops split by the frozen entry's provenance** (the PRIOR fallback is the STEP38 15 mm–1.5 m regime and must not hide in the aggregate):

| entry | n PARTIAL | false stops | rate |
|---|---|---|---|
| trusted | 39 | 1 | 0.026 |
| prior | 33 | 11 | 0.333 |

**Table 1 — vf_hat against the truth, live (STEP53 (b))** (true-vf bins, LIVE frames):

| true vf bin | n | true med | vf_hat med | MAE | frac vf_hat >= 0.90 |
|---|---|---|---|---|---|
| [0.1, 0.5) | 5273 | 0.325 | 0.441 | 0.2724 | 0.177 |
| [0.5, 0.7) | 3979 | 0.599 | 0.644 | 0.1073 | 0.053 |
| [0.7, 0.9) | 11500 | 0.815 | 0.824 | 0.1242 | 0.170 |
| [0.9, 1.01) | 113472 | 1.000 | 1.007 | 0.0390 | 0.980 |

**Table 1 — vf_hat against the truth, TRACKED (item 2)** (true-vf bins, LIVE frames):

| true vf bin | n | true med | vf_hat med | MAE | frac vf_hat >= 0.90 |
|---|---|---|---|---|---|
| [0.1, 0.5) | 5600 | 0.331 | 0.297 | 0.0974 | 0.020 |
| [0.5, 0.7) | 4100 | 0.595 | 0.589 | 0.1168 | 0.068 |
| [0.7, 0.9) | 11156 | 0.815 | 0.753 | 0.1368 | 0.142 |
| [0.9, 1.01) | 113348 | 1.000 | 0.941 | 0.0867 | 0.658 |

Comparator, STEP53 §4: false stops **0.181** (bar 0.02 then, 0.05 now), stops-at-truly-CLEAR **0.63**, latch 2.22 / 4.79 mm, 0 of 1039 latches > 20 mm.
