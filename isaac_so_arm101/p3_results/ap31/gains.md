### AP-3.1 item 1 — pointing gains at A = 0.45, projection ON (--wall-aware), K = 3, 128 envs

Seeds: [12345, 12346, 12347]. Bars: LIVE-zone >= 0.95, in_view >= 0.99, band on EVERY env, inter-arm >= 0.20 m.

| kp | wmax | LIVE-zone | >= 0.95 | in_view | band(e) 0.90-1.10 | band(guard) 0.95-1.10 | r/r0 min | inter-arm | tight<15 | exec/cmd | CBF | VERDICT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.12 | 0.9335–0.9335 | FAIL | 1.0000 | 128/128 | 19/128 | 0.9333 | 0.325 | 0.598–0.598 | 0.814 | 0.463 | fail |
| 1.0 | 0.15 | 0.9467–0.9467 | FAIL | 1.0000 | 128/128 | 11/128 | 0.9346 | 0.341 | 0.572–0.572 | 0.833 | 0.504 | fail |
| 2.0 | 0.12 | 0.9409–0.9409 | FAIL | 1.0000 | 128/128 | 17/128 | 0.9381 | 0.362 | 0.613–0.613 | 0.821 | 0.473 | fail |
| 2.0 | 0.15 | 0.9424–0.9567 | FAIL | 0.9993 | 128/128, 128/128, 127/128 | 9/128, 8/128, 10/128 | 0.9314 | 0.370 | 0.584–0.592 | 0.833 | 0.515 | fail |

Comparator, STEP53 §5 (kp 1.0, wmax 0.12, 3 seeds): LIVE-zone 0.9247–0.9335 FAIL, in_view 1.0000, band(e) 128/128, inter-arm 0.325, tight 0.567–0.598.

Band definitions disagree on 4 cell(s): ['kp1.0_w0.12', 'kp1.0_w0.15', 'kp2.0_w0.12', 'kp2.0_w0.15']. band(e) is `aggregate_ap3_e.py`'s 0.90–1.10 (what STEP53 reported); band(guard) is the executor's own [0.95, 1.10] (ap1_osc.py:306-309). The PASS column uses band(e) for comparability with (e).

LIVE-zone trilateration self-check: max 0.030 px, bar 0.5 px.

**PRE-REGISTERED OUTCOME: no cell passes -> A_max = 0.30, STEP53 (c) stands.**
