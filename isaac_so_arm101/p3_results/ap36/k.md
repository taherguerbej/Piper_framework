### AP-3.6 A (STEP60) — the footprint ratio k, on 918,756 CLEAR+LIVE frames of 24 cells

`k = (n_red / true_vf) / n_fp_hat`. **k is the RENDERER against the ANALYTIC silhouette**, not one footprint model against another: `true_vf` is `vf_perenv` at the TRUE point with occluders at **4x supersample** (`CAMSS`), while `n_red` is the rendered red mask and `n_fp_hat` is `vf_perenv` at the claimed point at **native** resolution. The claimed-point term alone is `(r_hat/r_true)^2` = 1.006 (STEP59).

**Overall:** median **0.9963**, mean 0.9994, p10 0.9605, p90 1.0430, IQR 0.0408, sd 0.0372.

**k by true range r_true (m)**

| bin | frames | median k |
|---|---|---|
| < 0.35 | 362,452 | 0.9919 |
| 0.35–0.45 | 472,074 | 1.0000 |
| 0.45–0.55 | 84,230 | 1.0000 |
| 0.55–0.70 | 0 | — |
| >= 0.70 | 0 | — |

**k by border px (claimed kp to image edge)**

| bin | frames | median k |
|---|---|---|
| 20–30 | 947 | 0.9712 |
| 30–45 | 47,211 | 0.9915 |
| 45–60 | 691,305 | 0.9950 |
| >= 60 | 179,293 | 1.0000 |

**k by true vf**

| bin | frames | median k |
|---|---|---|
| 0.90–0.95 | 62,245 | 1.0022 |
| 0.95–0.99 | 67,299 | 0.9886 |
| 0.99–1.00 | 789,212 | 1.0000 |

**k by occluder pixels in footprint (occ_n)**

| bin | frames | median k |
|---|---|---|
| 0 | 724,555 | 1.0000 |
| 1–9 | 168,983 | 0.9933 |
| 10–49 | 25,218 | 0.9899 |
| >= 50 | 0 | — |

**k by bearing theta (deg, true)**

| bin | frames | median k |
|---|---|---|
| < 5 | 113,399 | 1.0038 |
| 5–10 | 205,294 | 1.0000 |
| 10–20 | 489,829 | 0.9925 |
| >= 20 | 110,234 | 0.9913 |

**The decisive contrast — is k a constant?**

| population | frames | median k |
|---|---|---|
| occ_n = 0 (no occluder in the footprint) | 724,555 | 1.0000 |
| occ_n >= 1 (occluded) | 194,201 | 0.9930 |

k at zero occlusion is **1.0000**; with occlusion **0.9930**. 
