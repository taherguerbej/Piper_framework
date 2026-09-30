# VEL15_RL_PREREG — Amendment 1 (2026-09-30, before the launch; supersedes nothing in §3 that concerns the halt branch)

Governs `VEL15_RL_PREREG_2026-09-17.md` (`422f0e85b`, sha256 `2a4d2a51…94d3d77`, unchanged). Written and committed BEFORE seed 0 is
launched. Reason: the project is closing (wrap-up W0, `PROJECT_STATE_FINAL_2026-09-30.md`); there is GPU time for one training run.

## What changes
1. **Seeds 1 and 2 are not trained under any outcome.** §1's "training seeds 0 → 1 → 2" and §3's three-seed claim clause are withdrawn
   for this line; they go to QUEUE.md with this document as their pre-registration.
2. **Non-halt branch, re-specified.** If the seed-0 paired Tango 95 % lower bound against circle 145 under `first_stop_v1` is > 0, the
   result is reported as a **single-seed diagnostic replication** under §3's three-way reading applied to seed 0 alone (*beats both* /
   *beats random only* = not a pass / *beats neither*), with the pre-recorded reading (b) and the mechanism readout. **No "learnable on the
   vel15 plant" claim is made from one seed**, no adoption, no rule change; the §3 disagreement threshold (v1 vs v2 reads) is recorded if
   it fires and the rule-change experiment is queued, not run.
3. **Plateau rule (§4):** recorded on seed 0 exactly as written (fired iteration, forgone gain, the 7.5 pp blindness caveat). The
   "enforced on seeds 1–2" consequence is void.

## What does not change
- The halt clause (§3, first bullet) is applied AS WRITTEN: lb ≤ 0 → "the negative result replicates on the faithful plant", branch stops.
- Comparators (145 / 121 primary, 168 / 140 secondary), |Δ| ≥ 4 floor, +6/384 minimum effect, scene namespace 30000, the runner
  `run_vel15_rl_seed0.sh`, the six validation cells, the readout — unchanged; source hashes verified at HEAD on 2026-09-30.
- Reading in the thesis either way: single seed, diagnostic class, plant-dependence clause of §0 intact.

## Procedural note
The 2026-09-17 01:25:52 launch attempt died within 60 s at iteration 0 (no checkpoint, no cells). Its directory is preserved as
`p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0_ABORTED_20260917_0126/` (with its runner log) and is not a result. The relaunch is a fresh
`wd1_wt0_seed0/`, same seeds, same gates.
