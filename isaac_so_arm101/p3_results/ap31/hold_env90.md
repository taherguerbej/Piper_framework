### AP-3.1 item 3 — env 90 (seed 12345, D4, A = 0.30, K = 3, stop = vf_hat, live denominator: the 3-without-2 control)

| cell | stop k | vf at stop | vf min (k) | vf end | cam travel max / end mm | |dq| rad | theta stop → end (max) | re-entries |
|---|---|---|---|---|---|---|---|---|
| STEP53 §8 reference (task hold, old run) | 14 | 0.80 | **0.46** (343) | 0.46 | 111 / 109 | 2.01 | 13.7 → 1.6 (16.7) | 0  |
| task hold, current code (A/B control) | 14 | 0.80 | **0.46** (448) | 0.46 | 111 / 109 | 2.06 | 13.7 → 0.1 (17.0) | 0  |
| JOINT hold + hysteresis (item 3) | 194 | 0.80 | **0.80** (249) | 0.80 | 1 / 0 | 0.00 | 13.4 → 13.5 (13.6) | 3 [135, 173, 181] |

vf traces from the stop (k: vf):
- STEP53 §8 reference (task hold, old run): 14:0.80  64:0.69  114:0.73  164:0.77  214:0.79  264:0.62  314:0.48  359:0.47
- task hold, current code (A/B control): 14:0.80  64:0.69  114:0.73  164:0.77  214:0.78  264:0.60  314:0.48  449:0.46
- JOINT hold + hysteresis (item 3): 194:0.80  244:0.80  294:0.80  344:0.80  394:0.80  444:0.80  449:0.80

**Pre-registered (post-stop vf no longer degrades 0.88 → 0.46): PASS** — joint hold vf min 0.80, end 0.80; camera travel 1 mm vs the reference's 109 mm.
