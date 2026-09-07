### AP-3.1 item 4 — radial/tangential split, sustained a3 = +1 (r* = 1.10 r0), A = 0.30 orbit, seed 12345

**Bit-identity (w_r = w_t = 1, both item-3 and item-4 edits in):** [A/A] wall_j6free_A0.30_seed12345 vs bitid_default_seed12345: 80 arrays/scalars compared -> IDENTICAL

| w_r | approach frames | exec/cmd radial, approach (bar >= 0.5) | p25 | all-frames med | from range_m | LIVE-zone (>= 0.95) | in_view | band(e) | inter-arm (>= 0.20) | tight<15 | CBF | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 117332 (0.955) | **+0.013** | -0.128 | +0.018 | +0.029 | 0.8598 | 0.9907 | 87/128 | 0.388 | 0.635 | 0.568 | co-primaries broken |
| 2 | 114953 (0.935) | **-0.002** | -0.087 | +0.002 | +0.009 | 0.8718 | 0.9863 | 67/128 | 0.381 | 0.622 | 0.573 | co-primaries broken |
| 5 | 102684 (0.836) | **+0.202** | -0.038 | +0.227 | +0.036 | 0.8814 | 0.9951 | 31/128 | 0.426 | 0.186 | 0.544 | co-primaries broken |
| 10 | 97470 (0.793) | **+0.313** | -0.054 | +0.360 | +0.041 | 0.8051 | 0.9998 | 27/128 | 0.410 | 0.130 | 0.533 | co-primaries broken |

Comparator, STEP53 §1: executed/commanded radial −0.08 median (all frames, sustained), the range task buried in the one-block solve.

**Pre-registered: NO w_r reaches 0.5 with co-primaries intact → item 4 STOPS. a3's trainability returns to the operator; the ceiling ratio per w_r is the table above.**
