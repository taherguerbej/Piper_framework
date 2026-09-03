# STEP 31 — SAVEPOINT 2026-09-03: where the project stands after the hold study, and how to proceed

Session covered STEP29 (V9), STEP30 (hand-eye sweep, acquisition finding, architecture
critique) and the V3 strategy proposal. Policy untouched throughout (`model_399.pt`), no
head changed, no adapter written, nothing committed. Read this before the three STEP
handoffs; it tells you which of their numbers to carry and which to replicate.

---

## 1. WHAT IS TRUE NOW (carry these)

| claim | number | source | seeds |
|---|---|---|---|
| v5-S tolerates any bearing that EXISTS, at HIDDEN quality | V3 clean, 5.95° applied | STEP27 | 3 |
| camera-frame hold on all no-target degrades BOTH conditions | tight −0.045 moving / −0.025 static vs V7c-cam; gate ratio blind | STEP29 | 3 |
| world-frame hold rescues that, flat to 20° hand-eye rotation | moving 0.370/0.370/0.368/0.368 at 0/5/10/20°, 0.360 at 45°; camera 0.325; baseline 0.385 | STEP30 §1.1 | 3 |
| at the out-of-frustum-only rate the hold frame is irrelevant | all spans overlap to 45°; held-step err 8.9→19.4° with no metric motion | STEP30 §1.2 | 3 |
| ordering | emit-through-occlusion (V7c) > world-hold-all (gap 0.015) ≫ camera-hold-all | STEP30 | 3 |
| no existing output separates in-frustum occlusion from out-of-frustum | best oriented AUROC 0.687 vs 0.95 bar | STEP28 C | 3 ckpts |
| STEP27/28 `tight<15` tables are the MOVING rollout only; V4a degraded in both columns unreported; no verdict flips | | STEP29 §4 | — |
| pilot occlusion is manufactured on the target ray, not viewpoint-dependent | PARTIAL 680/680 planted occluder, 0/680 edge-clipped; 72/5000 = 1.4 % viewpoint-dependent | STEP30 §3 | 5k frames |

## 2. WHAT IS PROBABLY TRUE (replicate before building on it — ONE seed)

| claim | number | source |
|---|---|---|
| static in-view 0.78 is bimodal: ~10 % of envs never acquire in 35 s WITH the true bearing | envs<0.1 = 10.5 % privileged / 11.1 % V7c; never-acquired 9.2 % | STEP30 §2, seed 12345 |
| median first acquisition 5.6 s, p90 10.4 s (past the 3 s settle) | 169 / 311 steps | same |
| once acquired, the target leaves the frustum on ~5 % of steps | held_frac 0.048–0.053 | same |
| moving condition collapses never-acquired to 0.4 % | | same |

Replication is ~2 min (`--variant V7c --seed 12346/12347`; the diagnostics are in the eval now).

## 3. RETRACTIONS AND NEAR-MISSES THIS SESSION

- **The pre-registered STEP29 reading "STATIC will be clean" was wrong** — the camera arm
  searches in both conditions; the observer's own rotation breaks a camera-frame hold.
- **First draft of the STEP30 sweep was silently invalid.** `quat_mul(q, identity)` is not
  bit-exact in IsaacLab (Karatsuba form); a 1-ulp perturbation moved V7c seed 12345 from
  ratio 1.046566 to 1.045699. Caught by the repro check before any sweep point was read;
  fixed (zero-error path bypasses `quat_mul`); one contaminated dir deleted and re-run.
  **Rule going forward: any eval-side edit on the observation path gets a bit-identity
  re-run of a known comparator before its sweep.**
- A first cut of the PARTIAL cause split (clip-factor from `n_unoccluded/n_analytic`)
  was a rasterisation artefact (CLEAR frames also scored 0.96) and was replaced by a
  geometric disc-crosses-edge test. Only the geometric result is reported.

## 4. STATE OF THE TREE (uncommitted)

Modified: `scripts/rsl_rl/eval_v5s.py` (`--handeye-err-deg`, per-condition injector
diagnostics, per-env in-view quantiles), `scripts/rsl_rl/v5s_student_noise.py` (`V9`,
`handeye_err_deg`, held-step error, `never_acquired_frac`/`first_acq_step_*`).
New: `aggregate_v9_conditions.py`, `aggregate_v5s_handeye.py`, `run_v5s_handeye_sweep.sh`,
HANDOFF_STEP29/30/31, `PERCEPTION_CONTROL_STRATEGY_V3_2026-09-03.md`.
Results: 34 new launch dirs under `p3_results/v5s_noise/` (V9, V9w*, V7cw*, verify, diag)
+ `aggregate_v9_conditions.json`, `aggregate_handeye.json`, `phase4.log`, `phase5.log`.
Three bit-identity checks on disk: `_verify_V7ccam_repro2` (STEP29 edit),
`_verify_V7c_repro3` (STEP30 edit), `_diag_acq_{V7c,none}` (diagnostics edit) — all exact.
Also still untracked from 09-02: HANDOFF_STEP18–23, 26. Last commit `90c8e68dc` (STEP27+28).
Suggested commit boundary: one commit for the eval-side tooling + STEP29/30/31, a second
for the V3 strategy, so the strategy can be reverted independently of the measurements.

## 5. THE DECISION IN FRONT OF YOU

V3 (`PERCEPTION_CONTROL_STRATEGY_V3_2026-09-03.md`) replaces the three-regime
TRACK/RECOVER/SEARCH architecture with: **one left-arm controller (v5-S) fed from a
three-state bearing SOURCE (LIVE / BRIDGE = world hold with TTL / PRIOR), plus one
right-arm release gate on `c_hat ≥ 0.90`**, and adds a FIND workstream for the
never-acquired 10 %. It removes the `in_frustum` head, teacher replay, the Δvf RECOVER
policy and the camera hold, each with its number. It is a proposal; nothing in it is built.

What it does NOT settle, honestly: whether the real student's error structure matches the
injector (never tested — every result is the injector); BRIDGE under camera translation;
the TTL and release-gate constants (all marked unmeasured); and whether the 10 % are
unreachable or un-found.

## 6. HOW TO PROCEED — in this order, each a bounded sprint with its own handoff

1. **Phase 0 — regenerate the 5k pilot with the LD-1-fixed generator, re-validate OC-1.**
   STEP24 §183 records regeneration as NOT done; the release gate's 0.98 / zero-leak claim
   sits on labels with a 0.44 % error of the kind the gate exists to catch. Gate: precision
   ≥ 0.98 at ≤10 mm; leaks reported as `k / N`. This is the cheapest thing that could
   invalidate the right-arm half of V3, so it goes first.
2. **FIND reachability script** (new, pure kinematics, no rollout): for each never-acquired
   env (dump their target positions + anchors from a 3-seed `--variant V7c` run), does any
   left-arm configuration inside the 0.9 envelope place the target inside the 52.6°
   frustum? Decides spec problem vs policy problem before anything is built. Include the
   §2 replication (3 seeds) in the same sprint.
3. **Phase 1a — the real student checkpoint in the render loop**, LIVE + BRIDGE, no reacher.
   Gate: ratio and tight<15 per condition, 3 seeds, overlap V7c's spans ([1.0323, 1.0466];
   static [0.3797, 0.4160]; moving [0.3774, 0.3895]); LIVE/BRIDGE/PRIOR occupancy reported.
   This is the first number that is not the injector.
4. Phase 1b — v5-R behind the release gate; sweep N ∈ {5, 10, 20}, abort debounce
   ∈ {1, 3, 5}; false-release `k / N` with k = 0 required.
5. Phase 2 — regime R (fixed target per episode); TTL ∈ {1, 2, 4, ∞} s; hold range
   ∈ {stored, prior}; 5 mm translation error; reacquisition after an induced gap.
6. Phase 3 only after a measured deployment occlusion rate says it is needed.

Do not start with a RECOVER policy or a search prior — both were removed by measurement,
not preference (STEP30 §3–4). Do not retrain v5-S unless one of V3 §5's triggers fires.

## 7. STANDING RULES (unchanged, restated because they earned it this session)

- Gate ratio AND `tight<15 deg` co-primary, **per condition**, 3 seeds, non-overlap only.
- Every eval-side edit on the observation path: bit-identity re-run before the sweep.
- One launch dir per (variant × seed); diagnostics are per condition, not "last".
- A one-seed number is a lead, not a result — §2 above is the current list of those.
