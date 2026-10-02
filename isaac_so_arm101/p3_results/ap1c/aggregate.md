comparator D1r2n128 static: in_view (1.000, 1.000), tight<15 (0.892, 0.909). K = 3 leaves, full 0.9 envelope, range barrier 5 %, x4 raster on every cell, 128 envs, 3 seeds.

| J6 | A | \|v_tan\| cmd | in_view | tight<15 | vs cmp | drift p90 | v_tan real/cmd | radial share | CBF active | **barrier active** | **min r/r0 (barrier r0)** | **max r/r0** | **envs < 0.95 r0 (per seed)** | worst undershoot mm | min / max range m | raster win px | inter-arm min | J6 range/env |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| free | 0 | 0.00000 | 1.0000-1.0000 | 0.8573-0.8955 | overlaps | 0.0134-0.0166 | nan-nan | 0.175-0.192 | 0.244-0.256 | 0.285-0.292 | 0.9180-0.9203 | 1.0573-1.0887 | 89/76/81 | 8.44 | 0.207 / 0.515 | 151 | 0.403-0.420 | 0.972-1.065 |
| free | 0.20 | 0.00933 | 1.0000-1.0000 | 0.7669-0.8100 | DEGRADED | 0.0182-0.0204 | 0.915-0.959 | 0.093-0.102 | 0.351-0.378 | 0.437-0.458 | 0.9317-0.9345 | 1.0370-1.0944 | 111/111/109 | 4.70 | 0.205 / 0.515 | 196 | 0.391-0.404 | 1.689-1.694 |
| free | 0.30 | 0.01399 | 1.0000-1.0000 | 0.4820-0.5392 | DEGRADED | 0.0204-0.0221 | 0.879-0.887 | 0.124-0.131 | 0.479-0.489 | 0.527-0.556 | 0.9251-0.9347 | 1.0622-1.0728 | 128/128/126 | 5.90 | 0.206 / 0.515 | 221 | 0.374-0.398 | 2.177-2.192 |
| free | 0.45 | 0.02098 | 0.9981-1.0000 | 0.4047-0.4342 | DEGRADED | 0.0269-0.0299 | 0.827-0.834 | 0.124-0.128 | 0.550-0.555 | 0.569-0.574 | 0.9216-0.9312 | 1.0631-1.1071 | 128/128/128 | 13.03 | 0.206 / 0.517 | 399 | 0.369-0.391 | 2.210-2.223 |
| locked | 0.30 | 0.01399 | 0.9705-0.9911 | 0.5891-0.5931 | DEGRADED | 0.0198-0.0220 | 0.926-0.938 | 0.109-0.110 | 0.456-0.459 | 0.536-0.538 | 0.9084-0.9213 | 1.0520-1.0750 | 112/114/120 | 9.92 | 0.204 / 0.516 | 4992 | 0.086-0.243 | 0.071-0.082 |

| J6 | A | vf mean | PARTIAL-start (n/seed) | d(vf)/dt PARTIAL med /s | **CLEAR within 1 rev** | wall s |
|---|---|---|---|---|---|---|
| free | 0 | 0.871-0.917 | 0.172-0.211 (24/27/22) | 0.0062-0.0140 | 0.292-0.444 | 261 |
| free | 0.20 | 0.880-0.905 | 0.172-0.219 (24/28/22) | 0.0407-0.0449 | 0.417-0.643 | 292 |
| free | 0.30 | 0.874-0.891 | 0.172-0.219 (24/28/22) | 0.0521-0.0577 | 0.500-0.643 | 272 |
| free | 0.45 | 0.865-0.878 | 0.172-0.219 (24/28/22) | 0.0611-0.0728 | 0.500-0.643 | 283 |
| locked | 0.30 | 0.855-0.879 | 0.172-0.219 (24/28/22) | 0.0481-0.0553 | 0.417-0.607 | 476 |

### B4 — latch rows (student = retrained + D1d in BOTH; controller is the only axis)

| controller | latched (per seed) | within 40 steps | latch step med | p90 | max | latch err med mm | p95 | max | claim frac | c_hat med | theta at take-over | hold tight<15 | hold in_view | hold drift p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v5s | 113/113/115 of 128 | 0.8359-0.8828 | 9.000-9.000 | 9.000-14.800 | 111.000-181.000 | 1.644-2.033 | 4.817-5.893 | 9.005-9.866 | 0.843-0.880 | 0.999-0.999 | 8.466-9.435 | 0.814-0.846 | 1.000-1.000 | 0.0377-0.0390 |
| osc | 115/113/117 of 128 | 0.8516-0.8906 | 9.000-9.000 | 9.000-9.800 | 82.000-161.000 | 1.752-2.193 | 5.471-7.523 | 9.416-12.593 | 0.853-0.888 | 0.999-0.999 | 8.277-9.798 | 0.937-0.969 | 1.000-1.000 | 0.0244-0.0265 |

### pre-registered verdicts

| test | result |
|---|---|
| tight>=0.90 at A<=0.30 (free, every seed) | **False** |
| no env below 0.95 r0 (every cell, every seed, barrier r0) | **False** |
| no env below 0.95 r0 (ap1_osc.json global min) | **False** |
| recovery at A=0.30 inside/over STEP46 K=6 band 0.48-0.61 (NOT comparable, reported only) | **True** |
| recovery A=0.30 free vs A=0 (non-overlap, higher) | **True** |
| J6 free vs locked at A=0.30 on recovery | **overlaps** |
| J6 free vs locked at A=0.30 on tight | **DEGRADED** |
| latch v5s 128/128 within 40 steps, every seed | **False** |
| latch osc 128/128 within 40 steps, every seed | **False** |
| latch error median < 2 mm, both rows | **False** |
| osc row overlaps v5s row (latch step med) | **True** |
| osc row overlaps v5s row (latch err med) | **True** |
