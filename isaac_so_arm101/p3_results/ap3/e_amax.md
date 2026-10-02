### (e) A_max — A = 0.45 with the (o) projection, 3 seeds, K = 3

| cells | LIVE-zone (min–max) | ≥ 0.95 | in_view | envs in band | r/r0 min / max | inter-arm min (m) | tight<15 | recovery in 1 rev |
|---|---|---|---|---|---|---|---|---|
| A = 0.45, projection ON (this step) | 0.9247–0.9335 | FAIL | 1.0000–1.0000 | 128/128, 128/128, 128/128 | 0.930 / 1.075 | 0.325 | 0.567–0.598 | 0.458–0.556 |
| A = 0.30, projection ON (STEP50, the comparator) | 0.9712–0.9802 | **PASS** | 1.0000–1.0000 | 128/128, 128/128, 128/128 | 0.932 / 1.097 | 0.393 | 0.696–0.731 | 0.375–0.556 |
| A = 0.45, projection OFF (STEP49, which failed) | 0.9081–0.9162 | FAIL | 0.9981–1.0000 | 128/128, 127/128, 127/128 | 0.921 / 1.110 | 0.369 | 0.405–0.434 | 0.500–0.643 |

**A_max = 0.30** — all four bars do not hold at A = 0.45 with the projection.

Reconstruction self-check (the LIVE-zone trilateration): max 0.028 px, bar 0.5 px.
