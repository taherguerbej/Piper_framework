# AP first_stop_v1 — offline rescoring of existing trajectories

Primary: correct-stop@300. Fixed mixed pool; 384 planned scene cases per driver.
Counts below are descriptive. No CI, significance or NI decision is made.

## Episode outcomes

| Driver / scene seed | Correct stop @300 | True CLEAR @300 | Correct stop @150 | True CLEAR @150 | False stop @300 | Timeout @300 |
|---|---:|---:|---:|---:|---:|---:|
| circle / 12345 | 43/128 (33.59%) | 63/128 (49.22%) | 31/128 (24.22%) | 50/128 (39.06%) | 9/128 (7.03%) | 76/128 (59.38%) |
| circle / 12346 | 56/128 (43.75%) | 75/128 (58.59%) | 40/128 (31.25%) | 59/128 (46.09%) | 10/128 (7.81%) | 62/128 (48.44%) |
| circle / 12347 | 50/128 (39.06%) | 72/128 (56.25%) | 43/128 (33.59%) | 60/128 (46.88%) | 17/128 (13.28%) | 61/128 (47.66%) |
| circle / pooled | 149/384 (38.80%) | 210/384 (54.69%) | 114/384 (29.69%) | 169/384 (44.01%) | 36/384 (9.38%) | 199/384 (51.82%) |
| memory / 12345 | 53/128 (41.41%) | 76/128 (59.38%) | 34/128 (26.56%) | 58/128 (45.31%) | 16/128 (12.50%) | 59/128 (46.09%) |
| memory / 12346 | 66/128 (51.56%) | 79/128 (61.72%) | 45/128 (35.16%) | 64/128 (50.00%) | 16/128 (12.50%) | 46/128 (35.94%) |
| memory / 12347 | 59/128 (46.09%) | 85/128 (66.41%) | 40/128 (31.25%) | 64/128 (50.00%) | 20/128 (15.62%) | 49/128 (38.28%) |
| memory / pooled | 178/384 (46.35%) | 240/384 (62.50%) | 119/384 (30.99%) | 186/384 (48.44%) | 52/384 (13.54%) | 154/384 (40.10%) |
| oracle / 12345 | 57/128 (44.53%) | 73/128 (57.03%) | 38/128 (29.69%) | 64/128 (50.00%) | 14/128 (10.94%) | 57/128 (44.53%) |
| oracle / 12346 | 55/128 (42.97%) | 78/128 (60.94%) | 39/128 (30.47%) | 59/128 (46.09%) | 19/128 (14.84%) | 54/128 (42.19%) |
| oracle / 12347 | 58/128 (45.31%) | 82/128 (64.06%) | 38/128 (29.69%) | 67/128 (52.34%) | 17/128 (13.28%) | 53/128 (41.41%) |
| oracle / pooled | 170/384 (44.27%) | 233/384 (60.68%) | 115/384 (29.95%) | 190/384 (49.48%) | 50/384 (13.02%) | 164/384 (42.71%) |

## Historical comparison

Legacy A/B/C/D use the final assigned stop across the full recorded window; they are not first-stop@300 outcomes.

| Driver | Legacy CLEAR @150 / @300 | New CLEAR @150 / @300 | Legacy A / B / C / D | New A / B / C | CLEAR without correct stop |
|---|---:|---:|---:|---:|---:|
| circle | 180 / 227 | 169 / 210 | 159 / 39 / 186 / 0 | 149 / 36 / 199 | 61 |
| memory | 197 / 264 | 186 / 240 | 191 / 59 / 134 / 0 | 178 / 52 / 154 | 62 |
| oracle | 207 / 260 | 190 / 233 | 176 / 55 / 153 / 0 | 170 / 50 / 164 | 63 |

## Timing, conditioned on the named event

All times are elapsed steps; dt=1/30 s in these cells. Percentiles pool individual episodes.

| Driver | First CLEAR: n, median / p90 steps | Correct stop: n, median / p90 steps | CLEAR-to-correct-stop delay: n, median / p90 steps |
|---|---:|---:|---:|
| circle | 210, 39.5 / 217.4 | 149, 63.0 / 232.6 | 149, 10.0 / 99.2 |
| memory | 240, 48.0 / 207.1 | 178, 76.0 / 230.4 | 178, 9.5 / 109.0 |
| oracle | 233, 42.0 / 192.8 | 170, 73.0 / 239.5 | 170, 12.0 / 151.0 |

Per-seed timings and exact seconds are in summary.json. CLEAR timings condition on CLEAR before termination;
correct-stop and delay timings condition on A episodes. Timeouts are not imputed as event times.

## Trace audit

| Driver | Re-entry scenes / events | Final stop differs from first | Stop events >300 | First CLEAR after termination, by 300 | Stop exactly 300 | CLEAR exactly 300 |
|---|---:|---:|---:|---:|---:|---:|
| circle | 11 / 11 | 4 | 14 | 17 | 0 | 1 |
| memory | 22 / 22 | 16 | 24 | 24 | 0 | 0 |
| oracle | 19 / 19 | 13 | 13 | 27 | 0 | 0 |

## Paired descriptive counts on correct-stop@300

A/B below denote the compared drivers, not termination buckets.

| Pair / scene seed | N | Both | A only | B only | Neither | A minus B (pp) |
|---|---:|---:|---:|---:|---:|---:|
| memory_vs_circle / 12345 | 128 | 40 | 13 | 3 | 72 | +7.812 |
| memory_vs_circle / 12346 | 128 | 48 | 18 | 8 | 54 | +7.812 |
| memory_vs_circle / 12347 | 128 | 45 | 14 | 5 | 64 | +7.031 |
| memory_vs_circle / pooled | 384 | 133 | 45 | 16 | 190 | +7.552 |
| oracle_vs_memory / 12345 | 128 | 44 | 13 | 9 | 62 | +3.125 |
| oracle_vs_memory / 12346 | 128 | 50 | 5 | 16 | 57 | -8.594 |
| oracle_vs_memory / 12347 | 128 | 49 | 9 | 10 | 60 | -0.781 |
| oracle_vs_memory / pooled | 384 | 143 | 27 | 35 | 179 | -2.083 |

## Integrity and scope

Run status: **PASS**. See validation.json for individual checks.
All planned IDs are in per_env.json and per_env.csv; missing events use JSON null / empty CSV fields.
Matching covers all saved start fields and target_root. Placed leaf geometry is not archived, so its identity is unverified.
Configuration and student labels are checked against cell metadata/logs; current source hashes are not run-time build attestations.
Historical summaries are reproduced through the unchanged aggregator and compared to independently reconstructed rows.
This result does not validate a live terminal/reset wrapper or transfer to a newly trained student.
