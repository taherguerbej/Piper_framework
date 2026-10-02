### (g) the occluder-direction map, against the true leaf geometry

3 cells, every 5th control step. 4281 PARTIAL frame-envs; 4207 scored (coverage 0.983). Excluded: 42 not LIVE (keypoint < 20 px from the border), 34 with no occluding pixels found in the claimed footprint, 6 where no leaf occludes the true silhouette.

| estimator | within 22.5 deg (same sector) | within 45 deg | error med | p90 | bar 0.85 |
|---|---|---|---|---|---|
| argmax sector, vs the brief's truth (disc centres) | 0.490 | 0.759 | 23.1 deg | 81.0 deg | FAIL |
| count-weighted circular mean, same truth | 0.588 | 0.811 | – | – | – |
| argmax sector, vs the PIXEL-EXACT truth | 0.542 | 0.784 | 0.0 deg | 90.0 deg | FAIL |

The brief's truth is each disc's CENTRE, weighted by its occluding pixel count. A disc that clips the silhouette edge occludes far from its centre, so that proxy and the estimator can disagree while the estimator is right; the pixel-exact row is the same statistic computed from the true geometry instead of the depth buffer, and it is the one that isolates the ESTIMATOR.

| occluding pixels found | n | within 22.5 deg (pixel-exact truth) | within 45 deg | median true vf |
|---|---|---|---|---|
| 0–5 px | 50 | 0.540 | 0.680 | 0.89 |
| 5–20 px | 1774 | 0.734 | 0.917 | 0.82 |
| 20–50 px | 1989 | 0.421 | 0.685 | 0.59 |
| 50–∞ px | 394 | 0.287 | 0.701 | 0.39 |

A PASS puts the map into the observation of the history+map arm of Stage 1's ablation; it does not make it required. The ablation decides whether it helps recovery — correlation with the leaves cannot.
