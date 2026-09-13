# AP Phase A — implementation design (A1, A3, A4, A5)

**2026-09-12, `dev/hw-mainset`, on `3781c0232`.** Written from the four code maps and the completeness
critic (session scratchpad `maps/`), every line reference verified against the tree today. Designed
solo because the judge-panel workflow was refused by the session limit; adversarial verification of
the implementation is owed once the limit resets (§7).

Standing constraints that shaped every item: the no-op gate (`scripts/rsl_rl/stage0_noop_gate.py`
against `p3_results/ap31/radial/bitid_default_seed12345`, `--mode sweep`) must stay 84/84, so every
new behaviour is behind a flag whose default reproduces today's path; the frozen `first_stop_v1`
contract (JSON/MD/freeze SHAs, `ap_episode_first_stop_v1.py:30-36`) is never edited, so new cells are
scored by an ad-hoc path that calls `score_episode` directly; one Isaac process at a time; GPU commands
are handed back, never launched here.

---

## 0. What each item resolves, in one table

| item | the defect or gap | the design | verified how |
|---|---|---|---|
| A1 | V0's offline assembler pairs perception row t with action t−1 (`rl_ap_obs_spec_v0.py:116-123`); no online vector equals any stored row. `vf_hat` text says "non-claim" but the adapter gates on LIVE (`v5s_student_adapter.py:852`). `exec_over_cmd` is wall-projected-over-raw (`ap1_osc.py:320-336`), not realised, and reads 1.0 on held envs. No frame stack. | `RL_AP_OBS_SPEC_V1`: same-row alignment (o_k = perception k−1, action k−1); `vf_hat` 0.0 off-LIVE with `src_live` as the validity bit; `wall_pass_ratio`; two new deployable fields `stop_hot`, `stop_run_norm`; a stateful online assembler fed from new adapter attributes; `--log-obs-v1` hook writing `obs_v1.npz`; `FRAME_STACK` constant for Phase C | CPU replay test: online row-by-row == offline batch, bit-identical, on `k1_mixed/memory_seed12345` |
| A3-F1 | why D4's 55 CLEAR-but-timeout episodes never stopped (47 are still CLEAR at s_300; median first CLEAR at step 114) | per-CLEAR-step conjunct classifier of the (p) predicate; dominant cause per episode; full t_first_CLEAR and 300−t distributions; longest CLEAR and longest hot runs; all three drivers | self-check reproduces 178/384, 149/384, 170/384 and the 55/56/56 |
| A3-F2 | the AP executor has NO inter-arm constraint (`ap1_osc.py:297-489`); only distances are logged | distributions of `inter_arm_min` / `inter_all_min` with pre-declared bars (0.20 m from (o); a declared collision proxy), split by driver and phase; `cbf_env` as the constraint that does exist; verdict rule for the Phase-E deferral | counts reproduced from arrays; radii declared, not measured |
| A3-F5 | localisation error vs view quality | calibration script over `point_err_mm` (== ‖p_est_root − target_root‖ to 0.03 mm) by `vf_hat` and true-`vf` bands, two populations plus the fired (p) windows | band counts sum to row counts; 20/30 mm are candidate bars |
| A4 | executor direction from the true target (`ap1_osc.py:1009-1011`) | `--target-source student`: direction from the adapter's `b_out` (new live attribute), range kept privileged, degenerate fallback kept, per-step 3-D directions under BOTH bases logged; pre-declared bars scoped by `src`; circle × 3 seeds; re-run set if adopted | CPU: flag-off path unchanged (diff review + no-op gate command handed back) |
| A5 | no random comparator | `--driver random`: per-env `SeedSequence([seed, 5151, env_id])` heading table (T, N) built at construction, saved as `phi_random`; stuck rule exempt; one realisation per scene | CPU test on the table: deterministic, uniform, per-env independent, unit output |

---

## 1. A1 — `RL_AP_OBS_SPEC_V1` and the online assembler

### 1.1 Alignment (the fix)

Definition. The policy's decision at control step k reads **o_k = (perception after action k−1, action
k−1, executor report of action k−1, stop state at k)**. In the stored cells: perception = adapter row
k−1, action/report = ap2 row k−1 (`dirs`, `v_cmd`, `v_exec`, `claim_run`), because adapter row j and
ap2 row j are both post-step-j (`ap1_osc.py:1032` reset before `env.step` at :1110; `:1143`
appends after; the harness asserts `latched` identical, `:1378-1380`).

Offline batch: `assemble_from_cell(cell)` returns `X` of shape `(T, N, OBS_DIM)` with `X[j] = o_(j+1)`
built from adapter row j and ap2 row j — **no `[:-1]` shift** on any field. `o_0` is not
reconstructible from a stored cell (no s_0 adapter row, `rescore_ap_first_stop_v1.py:97`); it is logged
online from now on (§1.4). The equivalence test therefore covers o_1 … o_T.

Why this and not shifting perception: the online loop at the top of step k has exactly (adapter live
attributes = post-step k−1; `dirs`/`v_cmd`/`v_exec` of step k−1). Anything else would require the
policy to see an action before it is computed.

### 1.2 Fields (17 dims; V0's 12 fields kept, two added, one renamed)

| field | dim | value | source online | source offline |
|---|---|---|---|---|
| `bearing_cam` | 3 | unit, optical frame | `ada.last_b_out` (new) | `a['b_fed'][j]` |
| `range_norm` | 1 | clip(r/2, 0, 1) | `ada.output_range_norm[:,0]` | `clip(a['r_fed'][j]/2,0,1)` |
| `c_hat` | 1 | [0,1] | `ada.last_c_hat` (new) | `a['c_hat'][j]` |
| `claim` | 1 | 0/1 | `ada.last_claim` | `a['claim'][j]` |
| `vf_hat` | 1 | `nan→0.0`, clip [0, 1.5]; **0.0 means "not LIVE", read `src_live`** | `ada.last_vf_hat` | `a['vf_hat'][j]` |
| `claim_run_norm` | 1 | min(run,10)/10 | `ada._claim_run` | `z['claim_run'][j]` |
| `latched` | 1 | 0/1 | `ada.latched` | `a['latched'][j]` |
| **`wall_pass_ratio`** (was `exec_over_cmd`) | 1 | `|v_tan_cmd| / |v_tan_raw|` of step k−1, clip [0,1]; 1.0 at k=0 | prev-step `info['v_tan_cmd']`, `['v_tan_raw']` | `z['v_exec'][j] / z['v_cmd'][j]` |
| `last_action` | 2 | `dirs` of step k−1; (0,0) at k=0 | prev `dirs` | `z['dirs'][j]` |
| `src_live/bridge/prior` | 3 | one-hot of adapter `src` | `ada.last_src` (new) | `a['src'][j]` |
| **`stop_hot`** (new) | 1 | 1[ isfinite(vf_hat) ∧ 0.90 ≤ vf_hat ≤ 1.036 ∧ claim ] — the frozen (p) predicate (`perception_spec_v1.py:121-123`) | from the fields above | same |
| **`stop_run_norm`** (new) | 1 | min(hot_run,10)/10, hot_run = consecutive `stop_hot`, reset on a miss; the assembler keeps its own counter | assembler state | assembler state replayed |

Decisions recorded. `vf_hat` clip stays 1.5 (VF_HAT_CLIP): 1.036 is the stop's *upper gate*
(`ap1_osc.py:1048`), not a clip; values in (1.036, 1.5] carry the information that the stop will not
fire, which `stop_hot` also encodes. `wall_pass_ratio` on a step with `v_cmd ≤ 1e-9` is 1.0, as V0;
under `first_stop_v1` those rows are post-terminal (amp = 0 only after a stop, `ap1_osc.py:1088`) and
never observed by a policy, which the spec docstring states. `stop_hot`/`stop_run_norm` are deployable
(they are the stop's own inputs) and give the policy the ten-frame hold state directly.

`FRAME_STACK = 4` is declared in the spec as the Phase-C wrapper contract (P8 used 4, P1's sim task 3;
neither showed a measured effect, so 4 is a convention, not a result). The per-step vector is what
this spec fixes; stacking is the wrapper's job. **Operator decision O1**: 4 vs 1.

Vocabulary in the docstring: target observations (deployable; P6) vs privileged observations (P6/P1);
the denylist stays and the ast test is retargeted at `rl_ap_obs_spec_v1.assemble_from_cell`.

### 1.3 Files

- **new** `scripts/rsl_rl/rl_ap_obs_spec_v1.py`: `SPEC_VERSION`, `FIELDS`, `OBS_DIM = 17`, `FRAME_STACK = 4`,
  `PRIVILEGED_DENYLIST` (copied), `field_index()`, `assemble_from_cell(cell) -> (X, idx)`,
  `class ObsV1Online` with `reset(N)`, `step(b_out, r_out_norm, c_hat, claim, vf_hat, claim_run,
  latched, src, prev_dirs, prev_v_cmd, prev_v_exec) -> np.ndarray (N, 17)` (numpy/torch-agnostic:
  inputs converted with `np.asarray(..., float64)`), and `stop_hot_from(vf_hat, claim)`.
- **new** `scripts/rsl_rl/test_obs_v1_equivalence.py`: replays one cell through `ObsV1Online` and
  asserts `np.array_equal` (NaN-free by construction) with `assemble_from_cell`; also re-runs the
  ast denylist check against V1; prints PASS/FAIL, exit code.
- **edit** `scripts/rsl_rl/v5s_student_adapter.py` after line 741: `self.last_b_out = b_out;
  self.last_src = src; self.last_c_hat = c_hat` (pure attribute stores; no behavioural change).
- **edit** `scripts/rsl_rl/ap1_osc.py`: flag `--log-obs-v1` (default off). When on and `AP2`: at the
  top of loop step t, after `ada.reset()` at k=0 and before the driver call, build `o_k` from the live
  attributes and the previous step's `dirs`/`info`; append. After the loop save
  `obs_v1.npz` with `X (T+1, N, 17)` = o_0..o_T (o_T appended after the loop), `stop_run`,
  `stop_run_mismatch`, `stop_run_checked`, and the spec version; online `X[1:]` equals the offline
  `assemble_from_cell` seeded from row 0. Default off → no new arrays, no new files, bit-identical path.

### 1.4 The k = 0 row

After `ada.reset()` at `ap1_osc.py:1032`, `last_b_out/last_src/last_c_hat/last_claim/last_vf_hat/
output_range_norm` still hold the accepted-start observation s_0 (reset clears `_acc`, `_claim_run`,
`latched`, `_last_range` — adapter `:674-684` — not the `last_*` attributes), so o_0 = (s_0
perception, `last_action` (0,0), `wall_pass_ratio` 1.0, `claim_run` 0, `latched` 0). That is what a
deployed policy would see at its first decision. Logged, not reconstructible.

### 1.5 Test (CPU)

```
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_obs_v1_equivalence.py p3_results/stage0b/k1_mixed/memory_seed12345
```
Asserts: finite; width 17 with exact index tiling; offline == online row by row for j = 0..359;
denylist clean. A second cell (circle) is run to show it is not driver-specific.

---

## 2. A3 — the three measurements (CPU, from stored arrays)

Shared loader `scripts/rsl_rl/phasea_common.py`: `load_cell(dir)` → dict of the npz files;
`episode_states(z, s, e)` → `[s_0] + vf[:, e]` float64 (the frozen convention, `ap_episode_first_stop_v1.py:92`);
`outcome(z, s, e, contract)` → `score_episode(...)`. Outputs go under `p3_results/phaseA/<F>/`
as `per_episode.csv` (F1) / `per_cell.csv` (F2) / `calibration.csv` + `failure_rates.csv` (F5), `summary.json` or `bands.json`, `REPORT.md`.

### 2.1 F1 — `scripts/rsl_rl/phasea_f1_timeout_decomposition.py`

For every cell in `k1_mixed` (3 drivers × 3 seeds) and every env: the frozen outcome; if TIMEOUT and
`true_clear_before_or_at_termination`, then for every CLEAR state k ≥ 1 (states[k] ≥ 0.90; adapter
row k−1) evaluate the (p) chain in order and record the **first failing conjunct**:

1. `src != 0` (not LIVE) → `not_live`
2. `c_hat < 0.90` → `c_hat_low`
3. `border_px < 20` → `border`
4. `not fk_clear` → `fk_blocked`
5. `not claim` (any other reason) → `claim_other`
6. `not isfinite(vf_hat) or vf_hat < 0.90` → `vf_hat_low`
7. `vf_hat > 1.036` → `vf_hat_high`
8. else `hot` — and if hot but the hot run never reaches 10 before the CLEAR run ends → `run_broken`

Per episode: `t_first_CLEAR`, `300 − t_first_CLEAR`, `n_clear_steps`, `longest_clear_run`,
`longest_hot_run`, `dominant_cause` (mode of the first-failing conjunct over CLEAR steps, with
`run_broken` if the longest hot run is in [1, 9] and no other cause dominates), `clear_at_s300`.
Per driver: histograms of the causes, the two distributions (min/p10/p50/p90/max), and the class table
"late-CLEAR (300 − t < 9: a 10-decision hold needs 9 transitions after the first CLEAR state) vs unstable
(longest CLEAR run < 10) vs run-broken (a hot run of 1..9 existed) vs stop-blind (CLEAR ≥ 10 consecutive and
never hot)". (Rev 2: the chain's first conjunct is `c_hat_none` (< 0.10) then `border`, because LIVE = c_hat ≥ 0.10
AND border ≥ 20 px — a `not_live` test first made `border` unreachable; ties → earliest conjunct.)
Self-check: A/B/C counts must equal STEP69's (178/149/170 correct; 55/56/56 CLEAR-timeouts).
D2 reading rule (pre-declared): the time-cost hypothesis is supported only if `late-CLEAR` is the
dominant class; if `stop-blind` dominates, the lever is the stop's sensitivity, not time.

### 2.2 F2 — `scripts/rsl_rl/phasea_f2_inter_arm.py`

Over the 10 cells with `inter_all_min` (9 `k1_mixed` + `stage0b/creep/n64_seed12345`) and the 27 with
`inter_arm_min`: per cell, per phase (drive rows amp > 0 vs hold), the distribution of both distances
(min/p1/p10/p50), the fraction of env-steps below **0.20 m** (the (o) co-primary,
`PERCEPTION_CONTROL_STRATEGY_V3:374-380`), below **`r_sum + 0.03`** where `r_sum` is a declared
link-radius sum (CLI `--r-sum`, default 0.10 m, **an assumption until read from the oscbf sphere
model** — the contract states 0.03 m margin on 17-sphere models but the radii are not in the fork's
python), and the fraction of env-steps with `cbf_env > 0` (the joint-rate CBF that does exist).
Origin-to-origin distance d bounds surface clearance from below by d − r_sum only if both links are
sphere-covered at their origins; the report says so. `inter_all_min` is capped at 0.300 m by the fixed
base/link1 pair, so only min/p1/p10 and the below-bar fractions are clearance statistics. **Verdict rule (pre-declared)**: the Phase-E
deferral stands if `inter_all_min` never falls below `r_sum + 0.03` on any drive row of any cell AND
the 0.20 m bar is crossed on < 1 % of drive env-steps; otherwise F2 escalates to the operator with the
offending cells.

### 2.3 F5 — `scripts/rsl_rl/phasea_f5_localisation.py`

e_p = `point_err_mm` (adapter) — proven equal to ‖`p_est_root` − `target_root`‖ to 0.03 mm on all
46,080 rows of one cell; the script re-checks this on every cell (`max |Δ| < 0.05 mm`, else abort).
Bands: `vf_hat` ∈ {[0,0.3), [0.3,0.4), [0.4,0.5), [0.5,0.6), [0.6,0.7), [0.7,0.8), [0.8,0.9), [0.9,1.036], (1.036,∞)}
on LIVE rows; true `vf` in the same bins on all rows. Populations: P_all = LIVE rows with finite
`vf_hat`; P_stable = P_all ∧ `win_stable`; P_fired = the adapter rows max(k−10, 0)..k−1 before each first
(p) stop (from the frozen outcome; a stop at k = 9 read the unarchived s_0). The gate band is closed at
1.036 to match the predicate. Per band and population: n, median, p90, p95,
P(e_p ≤ 20 mm), P(e_p ≤ 30 mm); per driver and pooled. Failure rates per band: non-LIVE, non-claim,
`c_hat < 0.10`. Output CSV + JSON (bands verbatim) + a markdown table. The 20/30 mm bars are
candidates (v5-R's `_ultra` funnel std 0.02 m, `dual_piper_v5r_env_cfg.py:284`; `success_at_3cm`,
`dual_piper_v5r_obs.py:266`).

---

## 3. A4 — `--target-source student`

### 3.1 Substitution (one axis: the direction source)

At `ap1_osc.py:1009-1011`, when `args_cli.target_source == "student"`:

```
b_opt  = ada.last_b_out            # unit, optical frame (adapter :514-517, :739); s_0 value at k=0 (§1.4)
fh_r   = R(T_meas) @ b_opt         # root frame direction
R_true = |p_tgt_true − p_cam_root| # range STAYS privileged (barrier R/R0, :313, :396-409, :1019)
p_tgt  = p_cam_root + R_true · fh_r
fh_w   = normalize(Rm_pre @ b_opt) # the driver's world basis
```

where `p_cam_root = T_meas[:, :3, 3]` and `p_tgt_true` is today's line 1009 value. OSC.step is
untouched: it receives a point at the true range along the student's direction, so `R`, `R0`, the
barrier and the rate CBF are bit-identical in law; only `fh`, `rt`, `up` and the pointing rows change.
The degenerate fallback at :316-317 is inherited. The oracle/planner probe keeps `p_cam_pre`
(:1063-1064) — irrelevant for circle. The direct-reset acceptance basis (:912-919) is untouched, so
the scene pool stays paired.

Non-LIVE rows: **`b_out` as fed** (BRIDGE re-projection, PRIOR box centre) — that is exactly what a
deployed executor receives; a hold-last-LIVE variant would be a second axis. `src` is logged so every
bar can be scoped.

Range remains privileged. This is the caveat that survives A4: the barrier's `R` and `R0` come from
the true target. Taking them from `r_fed` (last claimed range, adapter :724-726) is a different
executor (the barrier would freeze between claims) and is out of scope.

### 3.2 Logging (so the bars are measured, not reconstructed)

Flag `--log-frame` (default off; A4 cells set it): per step append `dir_true_w` and `dir_student_w`
(N,3) = `d0·rt + d1·up` under each basis (both computed every step from the same `dirs`), `src`, and
save `frame.npz`. New file → additive for the no-op gate, but off by default anyway.

### 3.3 Bars (pre-declared; M fixed in the task prompt)

1. Direction difference angle between `dir_true_w` and `dir_student_w`, driving rows, **scoped by
   `src`**: LIVE p95 ≤ **6.0°** (the V3 applied-noise level v5-S tolerated, STEP27:36 — a level shown
   harmless, not a break point; the offline pre-measurement gave 2.6–4.6° on LIVE rows, 20–44° over
   all rows because BRIDGE/PRIOR rows point at the hold or the prior). BRIDGE and PRIOR p50/p95
   reported, not gated.
2. Realised displacement: per-step ‖`dop`‖ and the finite-difference `v_real` median ratio
   student/true, reported.
3. Activity: `cbf_env` mean, `wall_exec` `ratio` mean and `n_walls` mean, student − true, reported.
4. Outcome: paired correct-stop@300 and true-CLEAR@300, student − true, Tango 95 % interval on the
   384 scenes; **non-inferiority margin M = 3 pp proposed** (≈ the k1_direct A/A band ±2.91 pp,
   STEP71 §4.3; the effect the thesis measures is +7.5 pp). Adopt iff bar 1 (LIVE) passes and the
   Tango lower limit of bar 4 (correct-stop) is above −M.

### 3.4 Cells

Test: circle × seeds 12345/12346/12347, `--target-source student --log-frame`, otherwise the
`run_stage0b_mixed.sh` flags (circle is open-loop in k, `ap1_osc.py:511-512`, so its `dirs` are
identical under both bases and the direction difference is the pure basis effect).
If adopted: memory and oracle × 3 seeds under `--target-source student` become the comparators
(the circle test cells are already the circle comparator) → 6 more cells. Scored by
`phasea_score_cells.py` (§5).

### 3.5 No-op gate

Default `--target-source true`: lines 1009-1011 execute today's code verbatim (the new branch is an
`if`). `--log-frame` off: nothing appended. Reference cell is `--mode sweep`, which does not enter the
AP2 branch at all. Command in §6.

---

## 4. A5 — `--driver random`

- `ap1_common.py` (CPU-importable): `random_heading_table(seed, N, T, tag=5151) -> np.ndarray (T, N)`
  float64, `phi[:, i] = default_rng(SeedSequence([seed, tag, i])).uniform(0, 2π, T)` — one stream
  per env, keyed by `(scene_seed, env_id)` exactly like the adapter's leaf placement
  (`v5s_student_adapter.py:94, 99`), so the row is paired and bit-reproducible.
- `Driver.__init__`: if kind == "random": `self.phi_tab = torch.from_numpy(random_heading_table(args_cli.seed, N, total_steps)).to(dev)`;
  `command()`: `self.phi = self.phi_tab[k]` for every k (hold rows draw too; amp = 0 makes them
  inert, and defining the stream over all rows keeps it independent of when envs stop). Stuck rule
  untouched (`:561` lists cue/cue_neg/memory only). `n_turn` stays 0.
- CLI: `--driver` choices + "random"; `RANDOM_DRIVER_TAG = 5151` constant; log line
  `[driver] random: per-env SeedSequence([seed, 5151, env]) table (T, N)`; `ap2.npz` gains
  `phi_random` (only for this driver — additive).
- One realisation per scene (STEP71 §4.2: pooling repeats is not a sample of 384).
- Test `scripts/rsl_rl/test_random_heading_table.py` (CPU): determinism (two calls equal),
  uniformity (pooled KS < 0.02 at T·N = 46,080, per-env KS p90 < 0.10), per-env independence (one pair
  |ρ| ≤ 4/√T, 300-pair mean ≤ 3/√(T·n), max ≤ 5/√T; all values distinct; lag cross-correlation env 0 vs env i
  shifted by i ≤ 5/√T — measured false-alarm rate 0.2 %), prefix stability in T and N, and `(cos, sin)` unit norm.
- Cells: random × 3 seeds under the `run_stage0b_mixed.sh` flags → `p3_results/phaseA/a5_random/`.
  Paired against circle and memory with Tango (§5).

---

## 5. Ad-hoc scoring for new cells — `scripts/rsl_rl/phasea_score_cells.py`

`--cells DIR...` → per env `score_episode` with the frozen contract (loaded through `load_contract`,
which verifies the freeze SHAs and is not modified); writes `per_env.csv` and `summary.json` per cell.
`--pair A_GLOB B_GLOB` → 3-seed concatenation, `scene_fingerprint` guard (`report_ap_paired_stats.py:43-53`),
`paired_table`, Tango 95 %, Nam NI at `--margin`, exact McNemar p — the A2 A/A rows, the A4 rows
and the A5 rows all go through this one path. The frozen `rescore_ap_first_stop_v1.py` is untouched.

---

## 6. Handback GPU commands (operator launches; one at a time)

All from `/mnt/data/isaac_so_arm101`, prefix `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py`, BASE and AP2 exactly as `scripts/rsl_rl/run_stage0b_mixed.sh:10-15`.

No-op gate after the edits (≈ 90–115 s):
```
scripts/rsl_rl/run_ap31_radial.sh   # or: ap1_osc.py --outdir p3_results/phaseA/noop_check $BASE_ap31 --mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_noop_gate.py p3_results/ap31/radial/bitid_default_seed12345 p3_results/phaseA/noop_check
```
A4 (3 cells): `--outdir p3_results/phaseA/a4_student/circle_seed$S $BASE $AP2 --driver circle --seed $S --target-source student --log-frame --log-obs-v1`, S ∈ {12345, 12346, 12347}.
A2 (3 cells): `--outdir p3_results/phaseA/a2_aa/memory_seed12345_rep$R $BASE $AP2 --driver memory --seed 12345 [--target-source student if adopted]`, R ∈ {1, 2, 3}.
A5 (3 cells): `--outdir p3_results/phaseA/a5_random/random_seed$S $BASE $AP2 --driver random --seed $S [--target-source student if adopted]`.
If A4 adopts (6 cells): memory and oracle × 3 seeds with `--target-source student` under `p3_results/phaseA/a4_student/`.

---

## 7. Operator decisions and owed verification

- **O1** `FRAME_STACK` 4 (recommended) or 1.
- **O2** M for A4's outcome bar: 3 pp proposed; must be fixed before the A4 cells run.
- **O3** `--r-sum` for F2 (0.10 m assumed) — or point me at the oscbf sphere radii.
- **O4** whether A4's non-LIVE policy ("as fed") is the deployment you intend.
- Owed once the session limit resets: an adversarial review workflow over every file this design
  produces (correctness against the code, no-op safety, test validity), and a re-derivation of F1/F2/F5
  numbers by an independent agent.
