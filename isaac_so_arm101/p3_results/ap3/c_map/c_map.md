### (c) the map at K = 3 under the executor's geometry — existence WITHIN BUDGET

435 PARTIAL take-over states (circle, spiral, cue, cue_neg, memory, oracle × 3 seeds), leaves regenerated from the env RNG and checked against the cells' logged vf (max |dvf| 0.0009). CLEAR = analytic ×4 vf ≥ 0.9. Distance = the camera's own path: arc on the viewing sphere ((ii)–(iii)), straight-line displacement ((i)). Search capped at 14 cm.

| variant | existence 7 cm | existence 14 cm | dist med (cm) | dist p90 (cm) | unreachable ≤ 14 cm | CLEAR range med (m) | student err at that range (mm) |
|---|---|---|---|---|---|---|---|
| (i) joint walk, range free | 0.510 | 0.621 | 3.8 | 8.9 | 0.366 | 0.357 | 1.60 |
| (ii) constant range, all directions | 0.607 | 0.862 | 5.0 | 11.0 | 0.138 | 0.368 | 1.60 |
| (ii') constant range, executable directions | 0.607 | 0.862 | 5.0 | 11.0 | 0.138 | 0.368 | 1.60 |
| (iii) (ii') + outward to +10 % r0 | 0.607 | 0.862 | 5.0 | 11.0 | 0.138 | 0.368 | 1.60 |

Existence by budget (fraction of PARTIAL take-over states with a CLEAR viewpoint within):

| budget | (i) joint walk, range free | (ii) constant range, all directions | (ii') constant range, executable directions | (iii) (ii') + outward to +10 % r0 |
|---|---|---|---|---|
| 2 cm | 0.200 | 0.207 | 0.207 | 0.207 |
| 4 cm | 0.338 | 0.340 | 0.326 | 0.326 |
| 5.7 cm (150 steps executed x0.82) | 0.448 | 0.552 | 0.552 | 0.552 |
| 6.2 cm (150 steps executed x0.89) | 0.448 | 0.566 | 0.566 | 0.566 |
| 7 cm (150 steps nominal) | 0.510 | 0.607 | 0.607 | 0.607 |
| 10 cm | 0.579 | 0.759 | 0.759 | 0.759 |
| 11.5 cm (300 steps x0.82) | 0.593 | 0.814 | 0.814 | 0.814 |
| 12.5 cm (300 steps x0.89) | 0.607 | 0.828 | 0.828 | 0.828 |
| 14 cm (300 steps nominal) | 0.621 | 0.862 | 0.862 | 0.862 |

Gaps in existence within 14 cm (points):

- barrier (i)->(ii): -24.1
- walls (ii)->(ii'): +0.0
- outward (ii')->(iii): +0.0

READ THE SIGN of the first gap: (i) is NOT an upper bound on (ii). The joint walk moves the camera without re-pointing it, so a step that improves the leaf geometry can carry the target out of the image, where the label rule counts no visible pixels; the tangential sphere re-points at every probe (the oracle-probe convention). What the pair measures is therefore not the barrier's cost — the barrier costs nothing here — but that keeping the target FRAMED is worth more than letting the range float.

**Pre-registration for (f)**: 0.138 of PARTIAL starts have no CLEAR viewpoint within 14 cm under (ii′), and 0.393 none within 7 cm. That fraction is the BUDGET's, not the planner's, and is subtracted before (f)'s 0.70 bar is read. STEP51's oracle reached 0.384 at 150 steps and 0.575 at 300, i.e. 0.63 and 0.67 of what exists inside the same budget.

What outward changes AT ALL (the same direction and arc, +10% r0 against none): |Δvf| med 0.0031, p90 0.0108, max 0.049; probe poses that are CLEAR only with outward: 0.0000 of the grid at the median state, and 0.234 of states have any.

**Decision on `a₃`** (train the third dimension iff (iii) adds ≥ 10 points of existence within 14 cm over (ii′), or halves (ii′)'s p90, AND the added viewpoints' student range error stays ≤ 1.5× (ii′)'s): added +0.0 points, p90 11.0 vs 11.0 cm, 0 newly reachable states, error ratio nan → **MASK a₃ (r* ≡ r0)**.

Student error-vs-range is read from STEP46 §3.1's 0.25 m bins, which are coarser than the ±10 % band; the ratio above is therefore 1.00 unless a variant's viewpoints cross a bin edge.

Wall clock 16 s.
