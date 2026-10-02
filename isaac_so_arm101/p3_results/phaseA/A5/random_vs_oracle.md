# paired first_stop_v1 comparison: A5 random - oracle (true frame, k1_mixed)

| endpoint | n | A-only | B-only | net envs | delta pp | Tango lo | Tango hi | exact p | NI p (M=0.03) | non-inferior |
|---|---|---|---|---|---|---|---|---|---|---|
| correct_stop_at_300 | 384 | 15 | 54 | -39 | -10.16 | -14.46 | -6.114 | 2.613e-06 | 0.9997 | no |
| true_clear_at_300 | 384 | 12 | 66 | -54 | -14.06 | -18.54 | -9.891 | 3.486e-10 | 1 | no |
| correct_stop_at_150 | 384 | 12 | 25 | -13 | -3.385 | -6.699 | -0.2948 | 0.04703 | 0.5971 | no |

A = p3_results/phaseA/a5_random/random_seed12345, p3_results/phaseA/a5_random/random_seed12346, p3_results/phaseA/a5_random/random_seed12347
B = p3_results/stage0b/k1_mixed/oracle_seed12345, p3_results/stage0b/k1_mixed/oracle_seed12346, p3_results/stage0b/k1_mixed/oracle_seed12347
