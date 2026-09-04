  loaded A_student_seed12345/moving: T=1050 N=128 segments 6
  loaded A_student_seed12345/static: T=1050 N=128 segments 6
  loaded A_student_seed12346/moving: T=1050 N=128 segments 6
  loaded A_student_seed12346/static: T=1050 N=128 segments 6
  loaded A_student_seed12347/moving: T=1050 N=128 segments 6
  loaded A_student_seed12347/static: T=1050 N=128 segments 6

[1] MOVING attribution: claimed & >10 mm in-frustum frames = 19459; explained by a link within 0.04 m of the sightline: any arm 0.14553676961817155, right 0.11855696592836219, left 0.02867567706459736
      bin 0.00-0.30: bad    178  unexplained   146  err q50/q95 18/2338 mm
      bin 0.30-0.40: bad   5928  unexplained  4670  err q50/q95 13/1587 mm
      bin 0.40-0.50: bad  11126  unexplained  9686  err q50/q95 15/445 mm
      bin 0.50-0.70: bad   2227  unexplained  2125  err q50/q95 19/4597 mm
      bin 0.70-1.00: bad      0  unexplained     0

[2] MOVING precision @10 mm / recall of true-CLEAR, T_range 0.9, per bin (n in-frustum steps; true-CLEAR n)
| bin | n | n true-CLEAR | UNMASKED precision (false) | recall | MASKED precision (false) | recall |
|---|---|---|---|---|---|---|
| 0.00-0.30 | 43878 | 43577 | 0.9959 (178) | 0.9985 | **0.9966** (146) | 0.9983 |
| 0.30-0.40 | 171119 | 166769 | 0.9644 (5928) | 0.9794 | **0.9715** (4670) | 0.979 |
| 0.40-0.50 | 122778 | 116587 | 0.9014 (11126) | 0.931 | **0.9114** (9686) | 0.9301 |
| 0.50-0.70 | 13520 | 12892 | 0.7124 (2227) | 0.5844 | **0.7195** (2125) | 0.5839 |
  moving: worst masked precision below 1.0 m = 0.7195  -> FAIL (bar 0.98)

[3] MOVING T_range sweep, precision / recall per bin (masked | unmasked)
| T | 0.00-0.30 | 0.30-0.40 | 0.40-0.50 | 0.50-0.70 | 0.70-1.00 |
| 0.7 | 0.997/0.998 \| 0.996/0.999 | 0.971/0.979 \| 0.964/0.980 | 0.911/0.930 \| 0.901/0.931 | 0.717/0.586 \| 0.709/0.586 | —/— \| —/— |
| 0.8 | 0.997/0.998 \| 0.996/0.999 | 0.971/0.979 \| 0.964/0.979 | 0.911/0.930 \| 0.901/0.931 | 0.718/0.585 \| 0.711/0.586 | —/— \| —/— |
| 0.9 | 0.997/0.998 \| 0.996/0.999 | 0.971/0.979 \| 0.964/0.979 | 0.911/0.930 \| 0.901/0.931 | 0.720/0.584 \| 0.712/0.584 | —/— \| —/— |
| 0.95 | 0.997/0.998 \| 0.996/0.999 | 0.972/0.979 \| 0.965/0.979 | 0.912/0.930 \| 0.902/0.931 | 0.721/0.583 \| 0.714/0.583 | —/— \| —/— |
| 0.99 | 0.997/0.998 \| 0.996/0.998 | 0.972/0.979 \| 0.966/0.979 | 0.912/0.929 \| 0.903/0.930 | 0.723/0.581 \| 0.717/0.581 | —/— \| —/— |

[4] MOVING latch (masked claims, N=10, |dR|<10.0 mm): latched 384/384 envs, time-to-latch med/p90 [99.0, 99.0], latched-point err med/p95 [1.1972019483282033, 2.619657572238762] mm, FALSE latches 2/384; post-latch aborts (target fixed -> all false): OLD rule 262/384, MASKED rule (eps 20.0 mm, sustained 10) 100/384

[4] MOVING latch (unmasked claims, N=10, |dR|<10.0 mm): latched 384/384 envs, time-to-latch med/p90 [99.0, 99.0], latched-point err med/p95 [1.212656077538563, 2.9481895651907766] mm, FALSE latches 7/384; post-latch aborts (target fixed -> all false): OLD rule 264/384, MASKED rule (eps 20.0 mm, sustained 10) 102/384

[1] STATIC attribution: claimed & >10 mm in-frustum frames = 0; explained by a link within 0.04 m of the sightline: any arm None, right None, left None
      bin 0.00-0.30: bad      0  unexplained     0
      bin 0.30-0.40: bad      0  unexplained     0
      bin 0.40-0.50: bad      0  unexplained     0
      bin 0.50-0.70: bad      0  unexplained     0
      bin 0.70-1.00: bad      0  unexplained     0

[2] STATIC precision @10 mm / recall of true-CLEAR, T_range 0.9, per bin (n in-frustum steps; true-CLEAR n)
| bin | n | n true-CLEAR | UNMASKED precision (false) | recall | MASKED precision (false) | recall |
|---|---|---|---|---|---|---|
| 0.00-0.30 | 71145 | 71145 | 1.0000 (0) | 1.0 | **1.0** (0) | 1.0 |
| 0.30-0.40 | 193724 | 193724 | 1.0000 (0) | 1.0 | **1.0** (0) | 1.0 |
| 0.40-0.50 | 102551 | 102551 | 1.0000 (0) | 1.0 | **1.0** (0) | 1.0 |
| 0.50-0.70 | 1220 | 1220 | 1.0000 (0) | 1.0 | **1.0** (0) | 1.0 |
  static: worst masked precision below 1.0 m = 1.0000  -> PASS (bar 0.98)

[3] STATIC T_range sweep, precision / recall per bin (masked | unmasked)
| T | 0.00-0.30 | 0.30-0.40 | 0.40-0.50 | 0.50-0.70 | 0.70-1.00 |
| 0.7 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | —/— \| —/— |
| 0.8 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | —/— \| —/— |
| 0.9 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | —/— \| —/— |
| 0.95 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | —/— \| —/— |
| 0.99 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | 1.000/1.000 \| 1.000/1.000 | —/— \| —/— |

[4] STATIC latch (masked claims, N=10, |dR|<10.0 mm): latched 384/384 envs, time-to-latch med/p90 [99.0, 99.0], latched-point err med/p95 [1.091920287087114, 1.5824962838341181] mm, FALSE latches 0/384; post-latch aborts (target fixed -> all false): OLD rule 0/384, MASKED rule (eps 20.0 mm, sustained 10) 0/384

[4] STATIC latch (unmasked claims, N=10, |dR|<10.0 mm): latched 384/384 envs, time-to-latch med/p90 [99.0, 99.0], latched-point err med/p95 [1.091920287087114, 1.5824962838341181] mm, FALSE latches 0/384; post-latch aborts (target fixed -> all false): OLD rule 0/384, MASKED rule (eps 20.0 mm, sustained 10) 0/384
