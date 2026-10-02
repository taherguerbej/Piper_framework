# F2 — inter-arm distances during AP episodes

Cells with `inter_arm_min`: 29; with `inter_all_min`: 12.
Bars: 0.20 m ((o) co-primary); collision proxy r_sum + margin = 0.100 + 0.030 = 0.130 m (**r_sum is a declared assumption**).

**Caveat (review 2026-09-12):** `inter_all_min` is CAPPED at 0.300 m by two structurally fixed pairs (left/right base links and link1, whose origins sit 0.30 m apart on the fixed bases), so its p50 and anything above it are not clearance; min, p1, p10 and the below-bar fractions are unaffected, and a URDF-FK check in the review confirmed the sub-0.20 m minima are q-dependent proximities of moving links, not the fixed pair.

## Drive rows, inter_all_min (the honest one: every link pair)
| cell | driver | n | min | p1 | p10 | p50 | <0.20 | <0.130 |
|---|---|---|---|---|---|---|---|---|
| live_ap_20260912_225339 | memory | 1701 | 0.1914 | 0.1921 | 0.1972 | 0.2298 | 0.147 | 0 |
| live_ap_close_20260912_230352 | memory | 300 | 0.2377 | 0.2391 | 0.2466 | 0.2623 | 0 | 0 |
| stage0b/creep/n64_seed12345 | circle | 12851 | 0.112 | 0.1423 | 0.179 | 0.2611 | 0.1727 | 0.006536 |
| stage0b/k1_mixed/circle_seed12345 | circle | 28855 | 0.09547 | 0.1115 | 0.1632 | 0.2469 | 0.2329 | 0.03001 |
| stage0b/k1_mixed/circle_seed12346 | circle | 26144 | 0.06302 | 0.0966 | 0.1851 | 0.2598 | 0.157 | 0.03309 |
| stage0b/k1_mixed/circle_seed12347 | circle | 25540 | 0.08286 | 0.1098 | 0.169 | 0.2596 | 0.1904 | 0.04021 |
| stage0b/k1_mixed/memory_seed12345 | memory | 26536 | 0.0834 | 0.109 | 0.166 | 0.2508 | 0.2125 | 0.02988 |
| stage0b/k1_mixed/memory_seed12346 | memory | 24744 | 0.06818 | 0.1011 | 0.1718 | 0.2529 | 0.1793 | 0.03051 |
| stage0b/k1_mixed/memory_seed12347 | memory | 24517 | 0.0593 | 0.08092 | 0.1748 | 0.2574 | 0.1858 | 0.03834 |
| stage0b/k1_mixed/oracle_seed12345 | oracle | 25645 | 0.09271 | 0.1099 | 0.159 | 0.2527 | 0.2203 | 0.03584 |
| stage0b/k1_mixed/oracle_seed12346 | oracle | 25611 | 0.06605 | 0.1054 | 0.1571 | 0.2492 | 0.2029 | 0.04213 |
| stage0b/k1_mixed/oracle_seed12347 | oracle | 24926 | 0.07383 | 0.1017 | 0.1673 | 0.2597 | 0.2111 | 0.03466 |

## Drive rows, inter_arm_min (link3-6 only, 27 cells)
| cell | driver | n | min | p1 | p10 | p50 | <0.20 |
|---|---|---|---|---|---|---|---|
| live_ap_20260912_225339 | memory | 1701 | 0.2729 | 0.2738 | 0.3011 | 0.4104 | 0 |
| live_ap_close_20260912_230352 | memory | 300 | 0.3431 | 0.3455 | 0.3487 | 0.3738 | 0 |
| stage0/k1_direct/aa_memory_seed12345_rep1 | memory | 23339 | 0.1708 | 0.1797 | 0.2889 | 0.414 | 0.01962 |
| stage0/k1_direct/aa_memory_seed12345_rep2 | memory | 23187 | 0.1708 | 0.1797 | 0.2885 | 0.4138 | 0.01975 |
| stage0/k1_direct/circle_seed12345 | circle | 26365 | 0.1651 | 0.1912 | 0.2777 | 0.4092 | 0.01252 |
| stage0/k1_direct/circle_seed12346 | circle | 27514 | 0.1904 | 0.2081 | 0.2998 | 0.4135 | 0.003925 |
| stage0/k1_direct/circle_seed12347 | circle | 28191 | 0.1602 | 0.1887 | 0.3253 | 0.4262 | 0.0121 |
| stage0/k1_direct/memory_seed12345 | memory | 23323 | 0.1708 | 0.1797 | 0.2889 | 0.4139 | 0.01964 |
| stage0/k1_direct/memory_seed12346 | memory | 25667 | 0.178 | 0.2021 | 0.3084 | 0.4241 | 0.009351 |
| stage0/k1_direct/memory_seed12347 | memory | 25923 | 0.189 | 0.2121 | 0.3386 | 0.4317 | 0.005979 |
| stage0/k1_direct/oracle_seed12345 | oracle | 23229 | 0.183 | 0.2054 | 0.2824 | 0.411 | 0.007103 |
| stage0/k1_direct/oracle_seed12346 | oracle | 25934 | 0.1658 | 0.1927 | 0.2914 | 0.4165 | 0.01122 |
| stage0/k1_direct/oracle_seed12347 | oracle | 25490 | 0.1855 | 0.2151 | 0.3192 | 0.4303 | 0.00459 |
| stage0/k1_handoff/memory_seed12345 | memory | 19326 | 0.4155 | 0.4251 | 0.4342 | 0.4441 | 0 |
| stage0/k1_handoff/memory_seed12346 | memory | 18168 | 0.42 | 0.4249 | 0.4343 | 0.4436 | 0 |
| stage0/k1_handoff/memory_seed12347 | memory | 18915 | 0.4214 | 0.4259 | 0.4342 | 0.4436 | 0 |
| stage0/k1_stress/circle_seed12345 | circle | 31801 | 0.1651 | 0.1982 | 0.304 | 0.4102 | 0.01041 |
| stage0/k1_stress/memory_seed12345 | memory | 29656 | 0.09936 | 0.1983 | 0.3125 | 0.4208 | 0.01025 |
| stage0/k1_stress/oracle_seed12345 | oracle | 28377 | 0.09061 | 0.1983 | 0.313 | 0.4165 | 0.0104 |
| stage0b/creep/n64_seed12345 | circle | 12851 | 0.211 | 0.2267 | 0.329 | 0.4111 | 0 |
| stage0b/k1_mixed/circle_seed12345 | circle | 28855 | 0.1058 | 0.1809 | 0.2884 | 0.4143 | 0.01494 |
| stage0b/k1_mixed/circle_seed12346 | circle | 26144 | 0.1609 | 0.1892 | 0.3407 | 0.4286 | 0.01721 |
| stage0b/k1_mixed/circle_seed12347 | circle | 25540 | 0.2146 | 0.2263 | 0.3055 | 0.4307 | 0 |
| stage0b/k1_mixed/memory_seed12345 | memory | 26536 | 0.1057 | 0.1602 | 0.2976 | 0.4232 | 0.01624 |
| stage0b/k1_mixed/memory_seed12346 | memory | 24744 | 0.1639 | 0.1769 | 0.3466 | 0.4334 | 0.02041 |
| stage0b/k1_mixed/memory_seed12347 | memory | 24517 | 0.15 | 0.2306 | 0.3105 | 0.4344 | 0.006893 |
| stage0b/k1_mixed/oracle_seed12345 | oracle | 25645 | 0.104 | 0.1352 | 0.2852 | 0.4208 | 0.01743 |
| stage0b/k1_mixed/oracle_seed12346 | oracle | 25611 | 0.1251 | 0.1819 | 0.3198 | 0.4301 | 0.02175 |
| stage0b/k1_mixed/oracle_seed12347 | oracle | 24926 | 0.1475 | 0.2039 | 0.302 | 0.4318 | 0.009267 |

## The constraint that DOES exist: joint-rate CBF activity (cbf_env > 0), drive rows
| cell | driver | frac env-steps active | mean frac joints pinned |
|---|---|---|---|
| live_ap_20260912_225339 | memory | 0.8401 | 0.3264 |
| live_ap_close_20260912_230352 | memory | 1 | 0.2328 |
| stage0b/creep/n64_seed12345 | circle | 0.7974 | 0.3197 |
| stage0b/k1_mixed/circle_seed12345 | circle | 0.7657 | 0.3125 |
| stage0b/k1_mixed/circle_seed12346 | circle | 0.8168 | 0.3379 |
| stage0b/k1_mixed/circle_seed12347 | circle | 0.8254 | 0.3429 |
| stage0b/k1_mixed/memory_seed12345 | memory | 0.7968 | 0.3361 |
| stage0b/k1_mixed/memory_seed12346 | memory | 0.8531 | 0.3546 |
| stage0b/k1_mixed/memory_seed12347 | memory | 0.8132 | 0.3372 |
| stage0b/k1_mixed/oracle_seed12345 | oracle | 0.8391 | 0.351 |
| stage0b/k1_mixed/oracle_seed12346 | oracle | 0.8763 | 0.3659 |
| stage0b/k1_mixed/oracle_seed12347 | oracle | 0.8396 | 0.3625 |

## Verdict (pre-declared rule)
inter_all_min drive env-steps below 0.20 m: 48896/247370 = 19.7663%; cells with min below the collision bar 0.130 m: 10 [('stage0b/creep/n64_seed12345', 0.11196629703044891), ('stage0b/k1_mixed/circle_seed12345', 0.09546946734189987), ('stage0b/k1_mixed/circle_seed12346', 0.06302038580179214), ('stage0b/k1_mixed/circle_seed12347', 0.08285900205373764), ('stage0b/k1_mixed/memory_seed12345', 0.08340150862932205), ('stage0b/k1_mixed/memory_seed12346', 0.0681842640042305), ('stage0b/k1_mixed/memory_seed12347', 0.059300582855939865), ('stage0b/k1_mixed/oracle_seed12345', 0.09270517528057098), ('stage0b/k1_mixed/oracle_seed12346', 0.06604867428541183), ('stage0b/k1_mixed/oracle_seed12347', 0.07382906228303909)]
**Phase-E deferral DOES NOT STAND — escalate** under r_sum = 0.1 m.
