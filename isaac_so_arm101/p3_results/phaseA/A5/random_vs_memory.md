# paired first_stop_v1 comparison: A5 random - memory (true frame, k1_mixed)

| endpoint | n | A-only | B-only | net envs | delta pp | Tango lo | Tango hi | exact p | NI p (M=0.03) | non-inferior |
|---|---|---|---|---|---|---|---|---|---|---|
| correct_stop_at_300 | 384 | 12 | 59 | -47 | -12.24 | -16.57 | -8.225 | 1.348e-08 | 1 | no |
| true_clear_at_300 | 384 | 9 | 70 | -61 | -15.89 | -20.35 | -11.78 | 7.779e-13 | 1 | no |
| correct_stop_at_150 | 384 | 11 | 28 | -17 | -4.427 | -7.829 | -1.302 | 0.009475 | 0.8158 | no |

A = p3_results/phaseA/a5_random/random_seed12345, p3_results/phaseA/a5_random/random_seed12346, p3_results/phaseA/a5_random/random_seed12347
B = p3_results/stage0b/k1_mixed/memory_seed12345, p3_results/stage0b/k1_mixed/memory_seed12346, p3_results/stage0b/k1_mixed/memory_seed12347
