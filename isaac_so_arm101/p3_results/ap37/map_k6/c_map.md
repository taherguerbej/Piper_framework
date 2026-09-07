### (c) the map at K = 6 under the executor's geometry — existence WITHIN BUDGET

520 PARTIAL take-over states (planner_priv, planner_deploy, memory_priv, memory_deploy × 3 seeds), leaves regenerated from the env RNG and checked against the cells' logged vf (max |dvf| 0.0009). CLEAR = analytic ×4 vf ≥ 0.9. Distance = the camera's own path: arc on the viewing sphere ((ii)–(iii)), straight-line displacement ((i)). Search capped at 14 cm.

| variant | existence 7 cm | existence 14 cm | dist med (cm) | dist p90 (cm) | unreachable ≤ 14 cm | CLEAR range med (m) | student err at that range (mm) |
|---|---|---|---|---|---|---|---|
| (i) joint walk, range free | 0.462 | 0.569 | 3.4 | 10.2 | 0.408 | 0.361 | 1.60 |
| (ii) constant range, all directions | 0.569 | 0.838 | 5.0 | 11.2 | 0.162 | 0.372 | 1.60 |
| (ii') constant range, executable directions | 0.569 | 0.838 | 5.0 | 11.5 | 0.162 | 0.372 | 1.60 |
| (iii) (ii') + outward to +10 % r0 | 0.569 | 0.840 | 5.0 | 11.5 | 0.160 | 0.372 | 1.60 |

Existence by budget (fraction of PARTIAL take-over states with a CLEAR viewpoint within):

| budget | (i) joint walk, range free | (ii) constant range, all directions | (ii') constant range, executable directions | (iii) (ii') + outward to +10 % r0 |
|---|---|---|---|---|
| 2 cm | 0.192 | 0.238 | 0.238 | 0.238 |
| 4 cm | 0.323 | 0.362 | 0.362 | 0.362 |
| 5.7 cm (150 steps executed x0.82) | 0.438 | 0.485 | 0.477 | 0.477 |
| 6.2 cm (150 steps executed x0.89) | 0.438 | 0.500 | 0.500 | 0.500 |
| 7 cm (150 steps nominal) | 0.462 | 0.569 | 0.569 | 0.569 |
| 10 cm | 0.531 | 0.738 | 0.731 | 0.733 |
| 11.5 cm (300 steps x0.82) | 0.554 | 0.777 | 0.777 | 0.779 |
| 12.5 cm (300 steps x0.89) | 0.562 | 0.802 | 0.802 | 0.804 |
| 14 cm (300 steps nominal) | 0.569 | 0.838 | 0.838 | 0.840 |

Gaps in existence within 14 cm (points):

- barrier (i)->(ii): -26.9
- walls (ii)->(ii'): +0.0
- outward (ii')->(iii): +0.2

READ THE SIGN of the first gap: (i) is NOT an upper bound on (ii). The joint walk moves the camera without re-pointing it, so a step that improves the leaf geometry can carry the target out of the image, where the label rule counts no visible pixels; the tangential sphere re-points at every probe (the oracle-probe convention). What the pair measures is therefore not the barrier's cost — the barrier costs nothing here — but that keeping the target FRAMED is worth more than letting the range float.

**Pre-registration for (f)**: 0.162 of PARTIAL starts have no CLEAR viewpoint within 14 cm under (ii′), and 0.431 none within 7 cm. That fraction is the BUDGET's, not the planner's, and is subtracted before (f)'s 0.70 bar is read. STEP51's oracle reached 0.384 at 150 steps and 0.575 at 300, i.e. 0.67 and 0.69 of what exists inside the same budget.

What outward changes AT ALL (the same direction and arc, +10% r0 against none): |Δvf| med 0.0030, p90 0.0104, max 0.051; probe poses that are CLEAR only with outward: 0.0000 of the grid at the median state, and 0.302 of states have any.

**Decision on `a₃`** (train the third dimension iff (iii) adds ≥ 10 points of existence within 14 cm over (ii′), or halves (ii′)'s p90, AND the added viewpoints' student range error stays ≤ 1.5× (ii′)'s): added +0.2 points, p90 11.5 vs 11.5 cm, 1 newly reachable states, error ratio 1.59 → **MASK a₃ (r* ≡ r0)**.

Student error-vs-range is read from STEP46 §3.1's 0.25 m bins, which are coarser than the ±10 % band; the ratio above is therefore 1.00 unless a variant's viewpoints cross a bin edge.

Wall clock 25 s.
