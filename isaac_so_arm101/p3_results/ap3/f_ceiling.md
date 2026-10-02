### (f) the executor-aware ceiling

PARTIAL starts pooled over 3 seeds; success = the TRUE exit (analytic vf ≥ 0.90) within the horizon. The A/A band is ±2 envs pooled (STEP51 §2.4).

| row | PARTIAL starts | success at 150 | success at 300 | exec/cmd | fully blocked | in_view | inter-arm min |
|---|---|---|---|---|---|---|---|
| (f) planner, stop = true_vf | 72 | 0.417 (30) | 0.597 (43) | 0.794 | 0.036 | 1.000 | 0.400 |
| D5 greedy oracle (STEP51) | 73 | 0.384 (28) | 0.575 (42) | 0.760 | 0.071 | 1.000 | 0.400 |
| D4 memory ascent (STEP51) | 73 | 0.342 (25) | 0.562 (41) | 0.804 | 0.026 | 1.000 | 0.399 |
| D1 circle (STEP51) | 72 | 0.278 (20) | 0.417 (30) | 0.821 | 0.002 | 1.000 | 0.401 |

**(c)'s budget-limited residual, written down before this ran**: 0.393 of PARTIAL starts have no CLEAR viewpoint within 7 cm under (ii′), 0.138 none within 14 cm. Of what EXISTS inside the budget the planner reaches 0.687 at 150 and **0.693** at 300.

Pre-registered bar: ≥ 0.70 at 300 — raw 0.597 (FAIL); of what exists, 0.693 (FAIL). 
