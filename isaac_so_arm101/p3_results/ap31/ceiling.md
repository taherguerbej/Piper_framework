### AP-3.1 item 6 — the ceiling on the pinned executor (A = 0.30, live denominator, joint hold + hysteresis, w_r = 1)

Population: the pooled PARTIAL-start pool, 3 seeds (STEP53's 72 = 24 x 3). Success = TRUE exit (vf ≥ 0.90) within the horizon. A/A band ±2 envs on that pool = ±0.028.

| row | PARTIAL starts | success at 150 | success at 300 | of reachable at 300 | exec/cmd | fully blocked | in_view | inter-arm |
|---|---|---|---|---|---|---|---|---|
| (f) STEP53, task hold, live, stop = true_vf | 72 | 0.417 (30) | **0.597** (43) | **0.693** | 0.794 | 0.036 | 1.000 | 0.400 |
| item 6, pinned executor (w_r 1, joint hold, live), stop = true_vf | 73 | 0.425 (31) | **0.603** (44) | **0.699** | 0.793 | 0.037 | 1.000 | 0.399 |
| item 6, pinned executor (w_r 1, joint hold, live), stop = vf_hat | 72 | 0.375 (27) | **0.472** (34) | **0.548** | 0.761 | 0.033 | 1.000 | 0.399 |

(c)'s residual, pre-registered: 0.393 of PARTIAL starts have no CLEAR viewpoint within 7 cm, 0.138 none within 14 cm — subtracted before any verdict (the 'of reachable' column). Comparator STEP53 (f): 0.597 raw / 0.693 of reachable at 300.

**Stage 1's target = the true_vf row's 'of reachable at 300'; the D4 gap = that row minus D4 memory's 0.575 raw (STEP51) on the same pool. Written as numbers in the handoff.**
