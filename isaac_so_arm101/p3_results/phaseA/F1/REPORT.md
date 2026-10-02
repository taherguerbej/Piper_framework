# F1 — CLEAR-but-TIMEOUT decomposition (k1_mixed, 3 seeds, frozen first_stop_v1)

## Self-check against STEP69
| driver | correct@300 | expected | CLEAR-timeouts | expected | check |
|---|---|---|---|---|---|
| circle | 149 | 149 | 56 | 56 | PASS |
| memory | 178 | 178 | 55 | 55 | PASS |
| oracle | 170 | 170 | 56 | 56 | PASS |

## Classes and dominant causes
### circle: 56 CLEAR-but-TIMEOUT episodes, 35 still CLEAR at s_300
| class | n |
|---|---|
| run_broken | 26 |
| stop_blind | 25 |
| late_clear | 3 |
| unstable | 2 |

| dominant cause (episodes) | n |
|---|---|
| border | 17 |
| fk_blocked | 14 |
| c_hat_low | 13 |
| vf_hat_high | 8 |
| vf_hat_low | 2 |
| run_broken | 2 |

| first-failing conjunct (CLEAR states, pooled) | n |
|---|---|
| c_hat_low | 1786 |
| vf_hat_high | 1420 |
| border | 1265 |
| fk_blocked | 1226 |
| hot | 438 |
| c_hat_none | 112 |
| vf_hat_low | 53 |
| claim_other | 0 |
| not_live_other | 0 |

| quantity | min | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| t_first_CLEAR | 4 | 10 | 96.5 | 265.5 | 300 |
| 300 - t_first_CLEAR | 0 | 34.5 | 203.5 | 290 | 296 |
| longest CLEAR run | 1 | 11 | 86.5 | 228.5 | 291 |
| longest hot run | 0 | 0 | 1 | 7 | 9 |

### memory: 55 CLEAR-but-TIMEOUT episodes, 47 still CLEAR at s_300
| class | n |
|---|---|
| run_broken | 33 |
| stop_blind | 15 |
| unstable | 4 |
| late_clear | 3 |

| dominant cause (episodes) | n |
|---|---|
| c_hat_low | 16 |
| vf_hat_high | 16 |
| border | 10 |
| fk_blocked | 8 |
| vf_hat_low | 4 |
| run_broken | 1 |

| first-failing conjunct (CLEAR states, pooled) | n |
|---|---|
| vf_hat_high | 2285 |
| c_hat_low | 2128 |
| border | 1144 |
| fk_blocked | 1077 |
| hot | 525 |
| vf_hat_low | 311 |
| c_hat_none | 180 |
| claim_other | 0 |
| not_live_other | 0 |

| quantity | min | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| t_first_CLEAR | 4 | 10.4 | 114 | 270.8 | 297 |
| 300 - t_first_CLEAR | 3 | 29.2 | 186 | 289.6 | 296 |
| longest CLEAR run | 2 | 5.8 | 136 | 275.6 | 295 |
| longest hot run | 0 | 0 | 2 | 8 | 9 |

### oracle: 56 CLEAR-but-TIMEOUT episodes, 39 still CLEAR at s_300
| class | n |
|---|---|
| run_broken | 31 |
| stop_blind | 22 |
| unstable | 3 |

| dominant cause (episodes) | n |
|---|---|
| border | 17 |
| c_hat_low | 16 |
| fk_blocked | 12 |
| vf_hat_high | 8 |
| vf_hat_low | 3 |

| first-failing conjunct (CLEAR states, pooled) | n |
|---|---|
| c_hat_low | 2279 |
| vf_hat_high | 1582 |
| fk_blocked | 1543 |
| border | 1032 |
| hot | 570 |
| vf_hat_low | 198 |
| c_hat_none | 136 |
| claim_other | 0 |
| not_live_other | 0 |

| quantity | min | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| t_first_CLEAR | 4 | 11 | 102 | 227 | 286 |
| 300 - t_first_CLEAR | 14 | 73 | 198 | 289 | 296 |
| longest CLEAR run | 2 | 21 | 124.5 | 240.5 | 293 |
| longest hot run | 0 | 0 | 1.5 | 8 | 9 |

Classes: late_clear = fewer than 9 transitions left after the first CLEAR state; unstable = longest CLEAR run < 10; run_broken = a hot run of 1..9 existed (the hold started and broke); stop_blind = CLEAR >= 10 consecutive and never hot. 'hot' in the pooled table is a hold in progress, not a failing conjunct.
## D2 reading rule (pre-declared in the design)
The time-cost hypothesis is supported only if `late_clear` dominates; if `stop_blind` dominates, the lever is the stop's sensitivity (which conjunct fails is in the tables above), not time.
