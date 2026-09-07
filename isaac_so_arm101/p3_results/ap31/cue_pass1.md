### AP-3.1 item 5, pass 1 — the gated occluder cue on the existing (b)+(g) logs

Cells: ['true_vf_seed12345', 'true_vf_seed12346', 'true_vf_seed12347'], stride 5. Gate = 5 <= occ_n <= 20 px at 224x126, occ_n AS LOGGED (robot-link pixels NOT excluded — unquantified contamination, pass 2's job). NEW pre-registration: same-sector >= 0.70 on gate-open frames AND gate open on >= 0.25 of PARTIAL DRIVING frames.

| population | PARTIAL driving frames | gate open | gate-open frac (>= 0.25) | scored | same-sector, sector-vs-sector (>= 0.70) | within-45 | vs circ-mean | err med | verdict |
|---|---|---|---|---|---|---|---|---|---|
| all PARTIAL frames | 3191 | 1295 | **0.406** | 1887 | **0.729** | 0.911 | 0.589 | 0.0° | **PASS** |
| first 30 steps after RECOVER entry | 410 | 140 | **0.341** | 143 | **0.664** | 0.930 | 0.573 | 0.0° | **FAIL: same-sector** |

Comparator, STEP53 §7 (g): 0.734 on 5–20 px (1774 frames, stride 10, sector-vs-sector d_px, all PARTIAL frames); the 0.85 bar failed on all frames.

**Pass 1 FAILS → the cue is OUT of Stage 1 observation; pass 2 not run.**
