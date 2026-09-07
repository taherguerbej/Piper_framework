### AP-3.1 item 4 — coupling check, re-scoped

**As specified: UNEXECUTABLE.** r\* = 1.10 r0 was commanded; the plant reached a median max of **1.003 r0** (r0 run: 1.000). The two runs sit ~1 % apart in range (2 % in n_fp, under one quantum), so a cross-run Δvf_hat would be trivially small and prove nothing. Item 4's finding again: the executor cannot place the camera at 1.10 r0.

**Tested instead — the tracking law as an identity**, `n_fp_tracked · r_FK² = n_fp_entry · r_entry²` per env, per frame, on CLEAR envs over the excursions the plant did make (a frozen scalar fails this by the square of the excursion):

| run | CLEAR envs | frames | identity deviation med | max | verdict |
|---|---|---|---|---|---|
| coupling_rstar_r0_seed12345 | 97 | 34879 | 2.22e-16 | 6.66e-16 | **PASS** (float-exact) |
| coupling_rstar_1p10_seed12345 | 97 | 34920 | 2.22e-16 | 6.66e-16 | **PASS** (float-exact) |

**Physics on CLEAR frames with ≥ 2 % range excursion** — correlation of log-ratio-to-frame-0 with n_red's:

| run | excursion frames | corr(n_fp_tracked, n_red) | corr(n_fp_live, n_red) | vf_hat CLEAR med |
|---|---|---|---|---|
| coupling_rstar_r0_seed12345 | 21077 | 0.350 | 0.737 | 0.953 |
| coupling_rstar_1p10_seed12345 | 16449 | 0.015 | 0.765 | 0.937 |

**Verdict: the tracking law is implemented exactly (PASS); the range-cancellation it promises could not be exercised at 1.10 r0 because the executor does not get there. That is item 4's STOP finding, not item 2's.**
