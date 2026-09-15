# STEP92 — Seed 1 running under the other session's supervisor; the stored pre-fix comparator cells are PROVEN bit-compatible with the corrected evaluator (offline, every pose); the §6.1 analysis is frozen and dry-run; the patch and prereg files from the other session reviewed. Nothing launched, nothing committed

**2026-09-15 ~21:55, HEAD `62c772abd`. Two agent sessions on this line today: the other one (usage-limited at ~21:40) launched
`wd1_wt0_seed1` and wrote 13 files; this step picks up its open ends. CPU only.**

## 1. Live state (21:55)

| | |
|---|---|
| training | `wd1_wt0_seed1` PID 20048 under `artifacts/session5_seed1_2026-09-15/supervisor.py run` (PID 20044), launched 21:24 local; ~it 200/2000 |
| pace | **13 s/it while the other session's CPU audits ran beside it, 5.0–5.1 s/it once they stopped** (seed 2 averaged 6.5). Swap is FULL (2047/2047 MB), MemAvailable 1.4–3.8 GB, trainer RSS 6.7 GB. Every CPU job I ran here was `nice -n 15` and ≤ 25 s; keep it that way. ETA ≈ 00:30–01:00 local |
| supervisor scope | train → disjointness → `COMPLETE.json` → `ap_phase_d_health.py … --out health_seed1.json` → exit. It never validates or advances |
| GPU | 7.2 / 8.15 GB used by the trainer; nothing else may launch |

## 2. What the other session left (all untracked in the fork) and what I found reviewing it

| file | verdict |
|---|---|
| `AP_VHALT_AMENDMENT_2026-09-15.md` | correct framing: replaces PHASE_B §8 items 4–5 only, six paired Tango lower bounds > 0 → continue, else adaptive halt, INVALID ≠ FAIL, G1 stays benchmark-only. Nothing to change |
| `AP_DIAGNOSTICS_PREREG_2026-09-15.md` | Tier 1 = W=3 vs W=30 transitions on `vf_hat`, same rule; explicitly requires a FULL W history before fitting (the legacy D4 fits from 10). That is a stated choice, fine, but it means the W=30 hat arm is NOT the D4 rule on a different signal; the prereg compares long/short/circle only, never to D4 — consistent. Tier 2 schema (76-D actor = 68 + 8 true values, critic untouched, separate obs groups) is precise. Keep |
| `AP_READOUT_SPEC_2026-09-15.md` + `tools/ap_phase_d_readout.py` | **dry-run PASS** on stored cells (22 s): validation circle 161/384 (A 161 / B 32 / C 191), benchmark memory 178 vs circle 149, paired Δ +0.0755, Tango [0.037, 0.117] — the registered numbers; cross-pool pairing refused (PairingError, 384 mismatched keys); 10 observation-shift flags memory-vs-circle, all in `last_action`/`latched`/`src_prior`, as expected between drivers. 7 unit tests pass |
| `tools/ap_readability_audit.py` + `readability_first_episode.json` | first-episode-only, fully-valid-window version of STEP90: W=3 within-45° **0.380** vs shuffled 0.261; W=30 **0.487** vs 0.238 (identical to STEP90's V2). Both above chance; the 1 s window carries more. STEP90's numbers stand |
| `tools/ap_estimated_memory.py` + patch (`prepared/estimated_memory_harness.patch`) | `git apply --check` clean against HEAD. Static review of the harness anchors: `last_dop` is initialised to zeros at ap1_osc.py:602 and `exited` at :594 before the loop, `rt_w` is float64, `ada.last_vf_hat` is set only under the `-diag` student spec — the prepared commands use it. No defect found; still needs the live no-op gate (legacy mode) and a hat-mode smoke AFTER seed 1, per `patch_status.json` |
| `prepared/random_support_plan.json` | three `--driver random` cells on 22345–7 from `grid.eval_args` with the policy args removed; original harness. Ready |
| `prepared/validation_readout_manifest.json` | pointed at `analysis_freeze.json`, which did NOT exist → written here (§4) |
| `prepared/evaluator_comparator_confirmation.json` | PENDING placeholder; the readout refuses without PASS → resolved here (§3), left as a PROPOSED file for the operator to promote |

## 3. Evaluator/comparator compatibility — RESOLVED offline, exhaustively

The validation circle cells (pinned by the launcher, produced 09-13 01:52) and the nine `k1_mixed` benchmark cells predate the
`_vf_core` fix `62c772abd` (09-14 16:17). The fix changed the evaluator ONLY for poses whose un-clipped raster window exceeded the cap
2·pad + max(W, H) = 4992 px at ×4; every other pose is bit-identical (fix docstring, `test_ap1_vf_window.py`). So compatibility is a
per-pose geometric question answerable from the stored `p_cam` with no leaf geometry (`artifacts/session5_seed1_2026-09-15/evaluator_compat/`):

| cells | poses | over the cap | max pre-fix side |
|---|---|---|---|
| validation circle 22345 / 46 / 47 | 3 × 46 080 | **0 / 0 / 0** | 1388 / 461 / 1133 px |
| k1_mixed 12346, 12347 (circle, memory, oracle) | 6 × 46 080 | **0** | ≤ 624 px |
| k1_mixed 12345 circle / memory / oracle | 3 × 46 080 | **23 / 32 / 27** | 274 928 / 8136 / 162 807 px |

All 82 over-cap poses are **env 83 of scene seed 12345**, driving, pre-terminal, target 17–19 cm away but 2.5–3.7 cm in front of the lens
plane (≈ 80° off-axis). Under the FIXED evaluator the bare-target footprint has no pixel inside the label grid (vf 0); leaves can only
lower it; the stored vf there is 0. So both evaluators return 0 on every affected pose and every stored cell is exactly what the corrected
evaluator would produce. **Consequences:** (i) the validation circle must NOT be re-run — it is pinned by the plan and now proven compatible;
(ii) the benchmark rows 149/178/170 and every STEP82/85/90 audit on them stand unchanged; (iii) `evaluator_comparator_confirmation.PROPOSED.json`
holds this with hashed sources and evidence; promote it with
`cp artifacts/session5_seed1_2026-09-15/prepared/evaluator_comparator_confirmation{.PROPOSED,}.json` if you accept the offline proof in place of
the "live evidence" the readout spec asked for (a live smoke cannot test stored cells; the offline check is the stronger one for this question).

## 4. Analysis freeze (written, `artifacts/session5_seed1_2026-09-15/analysis_freeze.json`)

12 sources hashed: readout, launcher, health tool, `phasea_common`, the two paired-stats modules, F5 localisation, obs specs v0/v1, the
frozen contract JSON, the V-HALT amendment and the readout spec; plus the training-plan hash. The readout verifies every hash at run
time and refuses on a mismatch, so any later edit to these files re-opens the freeze (regenerate the file, say why). Not committed
(house rule); commit when you commit the rest.

## 5. Order after seed 1 (unchanged from the plan; the only edits are the two arrows)

`COMPLETE` + `health_seed1.json` (automatic) → read health → promote the confirmation (§3) → random support ×3 (`random_support_plan.json`,
≈ 5 min GPU, original harness) → `validate wd1_wt0` (launcher; ≈ 20 min) → `tools/ap_phase_d_readout.py --manifest prepared/validation_readout_manifest.json --out …`
→ V-HALT read → Tier 1 (patch → isolated checkout → no-op gate → hat smoke → W=3 / W=30 × 3 seeds) → Tier 2.

## 6. Traps added today

- CPU analysis beside a training run more than doubles its iteration time on this box (swap full); `nice -n 15`, short jobs, or wait.
- The launcher pins the validation circle `.npz` files: re-running them invalidates the plan.
- `np.diff(a, 0)` is n=0, not axis=0 (STEP90); always carry the shuffled-label control.
- Env 83 / seed 12345 spends up to 55 driving steps with the target ≈ 80° off-axis at 18 cm — far outside the frustum yet "in range"; a
  future start-sampler or cone audit should look at it.
