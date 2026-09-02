# Phase B head-to-head (checkpoint = best VAL median; val is the selection criterion and therefore optimistic; test/ood are clean)

| head | seed | sel. step | val med/p95 | test med/p95 | ood med/p95 | ood/test med | val med, last 4 evals | params | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| a | 20260901 | 5750 | 25.282/115.443 | 22.750/90.509 | 24.640/91.583 | 1.08 | 31.97 > 26.88 > 25.28 > 25.98 | 406,851 | 52.1 |
| a | 20260902 | 6000 (binding) | 28.791/127.179 | 21.815/86.963 | 25.292/111.571 | 1.16 | 30.13 > 32.49 > 30.85 > 28.79 | 406,851 | 47.4 |
| a | 20260903 | 6000 (binding) | 27.008/141.577 | 23.344/110.344 | 27.216/114.280 | 1.17 | 29.15 > 40.09 > 32.25 > 27.01 | 406,851 | 47.4 |
| b | 20260901 | 6000 (binding) | 1.826/5.318 | 1.552/5.468 | 1.759/5.926 | 1.13 | 1.89 > 1.97 > 2.01 > 1.83 | 406,861 | 52.2 |
| b | 20260902 | 2250 | 1.759/5.634 | 1.607/5.689 | 1.889/5.412 | 1.17 | 1.77 > 1.83 > 2.12 > 1.86 | 406,861 | 47.8 |
| b | 20260903 | 5750 | 1.983/8.024 | 1.844/6.243 | 2.009/6.406 | 1.09 | 2.05 > 2.49 > 1.98 > 2.34 | 406,861 | 50.3 |

## Across-run spread (min / mean / max over runs)

| head | split | median mm | p95 mm |
|---|---|---|---|
| a | val | 25.282 / 27.027 / 28.791 | 115.443 / 128.066 / 141.577 |
| a | test | 21.815 / 22.637 / 23.344 | 86.963 / 95.939 / 110.344 |
| a | ood | 24.640 / 25.716 / 27.216 | 91.583 / 105.812 / 114.280 |
| b | val | 1.759 / 1.856 / 1.983 | 5.318 / 6.325 / 8.024 |
| b | test | 1.552 / 1.668 / 1.844 | 5.468 / 5.800 / 6.243 |
| b | ood | 1.759 / 1.886 / 2.009 | 5.412 / 5.915 / 6.406 |

## Non-overlapping-range check (report only; the rule is the operator's)

- test|med: b<a outside spread = True, a<b outside spread = False
- test|p95: b<a outside spread = True, a<b outside spread = False
- ood|med: b<a outside spread = True, a<b outside spread = False
- ood|p95: b<a outside spread = True, a<b outside spread = False

## Baselines (CLEAR frames of each split, med/p95 mm)

| split | (i) train-mean XYZ | (ii) axis @ train-median range | (iii) baseline_estimate |
|---|---|---|---|
| val | 279.24/742.99 | 280.76/734.54 | 1.108/2.112 |
| test | 265.38/773.10 | 274.06/758.32 | 1.100/2.105 |
| ood | 269.21/753.36 | 274.90/750.93 | 1.063/2.152 |
