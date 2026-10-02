# paired first_stop_v1 comparison: A5 random - circle (true frame, k1_mixed)

| endpoint | n | A-only | B-only | net envs | delta pp | Tango lo | Tango hi | exact p | NI p (M=0.03) | non-inferior |
|---|---|---|---|---|---|---|---|---|---|---|
| correct_stop_at_300 | 384 | 18 | 36 | -18 | -4.688 | -8.584 | -0.9681 | 0.01983 | 0.8146 | no |
| true_clear_at_300 | 384 | 15 | 46 | -31 | -8.073 | -12.18 | -4.229 | 8.838e-05 | 0.995 | no |
| correct_stop_at_150 | 384 | 12 | 24 | -12 | -3.125 | -6.397 | -0.06575 | 0.06525 | 0.5321 | no |

A = p3_results/phaseA/a5_random/random_seed12345, p3_results/phaseA/a5_random/random_seed12346, p3_results/phaseA/a5_random/random_seed12347
B = p3_results/stage0b/k1_mixed/circle_seed12345, p3_results/stage0b/k1_mixed/circle_seed12346, p3_results/stage0b/k1_mixed/circle_seed12347
