# A2 — A/A, memory seed 12345, repeats under a2_aa (PREREG 2026-09-13)

runs: p3_results/phaseA/a2_aa/memory_seed12345_rep1, p3_results/phaseA/a2_aa/memory_seed12345_rep2, p3_results/phaseA/a2_aa/memory_seed12345_rep3; supplementary base: p3_results/stage0b/k1_mixed/memory_seed12345
distinct scenes per run: 128

## per-run totals
| run | correct_stop_at_300 | true_clear_at_300 | n_stopped |
|---|---|---|---|
| memory_seed12345_rep1 | 53 | 76 | 69 |
| memory_seed12345_rep2 | 53 | 76 | 69 |
| memory_seed12345_rep3 | 53 | 76 | 69 |
| memory_seed12345 | 53 | 76 | 69 |

## paired outcomes per pair (Tango 95 %; flip-prob upper bound only when 0 discordant)
| pair | kind | endpoint | n | A-only | B-only | net | delta pp | Tango lo | Tango hi | exact p | flip p upper % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| memory_seed12345_rep1-memory_seed12345_rep2 | prereg | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| memory_seed12345_rep1-memory_seed12345_rep2 | prereg | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| memory_seed12345_rep1-memory_seed12345_rep3 | prereg | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| memory_seed12345_rep1-memory_seed12345_rep3 | prereg | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| memory_seed12345_rep2-memory_seed12345_rep3 | prereg | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| memory_seed12345_rep2-memory_seed12345_rep3 | prereg | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep1 | supplementary | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep1 | supplementary | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep2 | supplementary | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep2 | supplementary | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep3 | supplementary | correct_stop_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |
| base-memory_seed12345_rep3 | supplementary | true_clear_at_300 | 128 | 0 | 0 | 0 | +0.000 | -2.914 | +2.914 | 1 | 2.313 |

## array-level differences per pair (STEP71 §4.1 read-out)
| pair | ap2 arrays differ | adapter arrays differ | bit-identical | vf identical | max|dvf| | max|dp_cam| mm | true_exit_step same | envs first-stop moved | max move (steps) |
|---|---|---|---|---|---|---|---|---|---|
| memory_seed12345_rep1-memory_seed12345_rep2 | 21/32 | 23/23 | no | no | 0.1979 | 127.10 | NO | 3 | 5 |
| memory_seed12345_rep1-memory_seed12345_rep3 | 22/32 | 23/23 | no | no | 0.1979 | 127.10 | NO | 5 | 9 |
| memory_seed12345_rep2-memory_seed12345_rep3 | 20/32 | 23/23 | no | no | 0.1651 | 20.09 | NO | 4 | 9 |
| base-memory_seed12345_rep1 | 20/32 | 23/23 | no | no | 0.2194 | 148.88 | NO | 4 | 150 |
| base-memory_seed12345_rep2 | 21/32 | 23/23 | no | no | 0.2194 | 148.88 | NO | 7 | 150 |
| base-memory_seed12345_rep3 | 22/32 | 23/23 | no | no | 0.2194 | 148.88 | NO | 5 | 150 |

## read-out

- A/A band on correct-stop@300, envelope of the three pre-registered pairwise Tango intervals: **[-2.914, +2.914] pp** (each interval is a 128-scene interval; never pooled).
- pairs with bit-identical `vf` among the three repeats: 0 (STEP71 found rep1 == rep2 in `vf` on k1_direct; no two repeats share vf here).
