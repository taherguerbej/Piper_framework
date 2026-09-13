# STEP73 — Phase A designed and built on CPU: the observation contract repaired, three measurements answered, the A4/A5 drivers coded; nine cells handed back

**2026-09-12 (rev 2, 2026-09-13 after the adversarial review, §10), `dev/hw-mainset`, on `3781c0232` (A0 commit) + uncommitted Phase A files.** Executes
`AP_PLAN_SHARPENED_2026-09-12.md` §2 Phase A (frozen rev 2): A0, A1, A3 (F1, F2, F5), the code for
A4 and A5, and the ad-hoc scorer every new cell will go through. **CPU only.** No Isaac, no renderer, no
CUDA, no training. The nine GPU cells of A4/A2/A5 and the no-op gate are handed back as commands (§6).

The judge-panel design workflow was refused by the session limit ("resets 7:10 pm"); the design
(`AP_PHASE_A_DESIGN_2026-09-12.md`) was therefore written solo from the four verified code maps and the
completeness critic, and an adversarial review of everything below is **owed** once the limit resets (§9).

---

## 0. The verdict in one table

| item | requirement (plan §2) | answer | where |
|---|---|---|---|
| A0 | copy the plan in; commit STEP71 + STEP72; shelve the coupled-execution code with a handoff | done: `3781c0232`; `oscbf-piper-fork/HANDOFF_AP_COUPLED_EXECUTION_v1_shelved_2026-09-12.md` (untracked) | §1 |
| A1 | fix the observation contract; online assembler; equivalence test; rename `exec_over_cmd`; frame stack from the spec | **`RL_AP_OBS_SPEC_V1` built**: same-row alignment, 17 dims (+`stop_hot`, +`stop_run_norm`), `wall_pass_ratio`; the CPU test proves the assembler's determinism and the V0→V1 alignment on 2 cells (46,080 rows each) and now carries an independent `stop_hot` oracle; **the live-loop equivalence is proven only by the first `--log-obs-v1` cell** (the test checks `obs_v1.npz` when present); `FRAME_STACK = 4` declared (O1) | §2 |
| A3-F1 | why D4 loses 55 CLEAR episodes | **run-broken 33, stop-blind 15, unstable 4, late-CLEAR 3** (of 55). The hold either never starts or breaks before 10: the failing conjunct on CLEAR states is c_hat < 0.90 (16 episodes), vf_hat > 1.036 (16), the **20 px border margin** (10), FK-blocked (8), vf_hat < 0.90 (4). Time is not the lever | §3.1 |
| A3-F2 | would an inter-arm constraint ever bind | **escalate**: `inter_all_min` reaches **6–11 cm** origin-to-origin in every k1_mixed cell (a URDF-FK check in the review confirmed these are q-dependent moving-link proximities); 19.8 % of drive env-steps below the 0.20 m (o) bar. The AP executor has NO inter-arm term. The plan's "clearance near 0.40 m" is the median only, and `inter_all_min`'s p50 is capped at 0.300 m by the fixed base pair | §3.2 |
| A3-F5 | localisation error by view quality | at `vf_hat ∈ [0.90, 1.036)`: median 2.6 mm, P(≤ 20 mm) 0.986 (all LIVE), 0.998 (stable); fired (p) windows 0.9997; `vf_hat > 1.036`: p95 444 mm on all LIVE rows, 0.75 within 20 mm — the upper gate is justified by localisation | §3.3 |
| A4 | deployable tangent frame, one axis | `--target-source student` coded (range stays privileged); `--log-frame` logs both bases per step; bars pre-declared, scoped by `src`; **3 cells handed back** | §4 |
| A5 | random-direction comparator | `--driver random` coded: per-env `SeedSequence([seed, 5151, env])` table, saved as `phi_random`; CPU test PASS; **3 cells handed back** | §5 |
| A2 | A/A on `k1_mixed` | **3 cells handed back**, scored by the ad-hoc path | §6 |
| scorer | new cells outside the frozen population | `phasea_score_cells.py`: `score_episode` direct + fingerprint-guarded Tango/Nam; **reproduces STEP71's memory − circle row exactly** (+29 envs, [+3.686, +11.66] pp, p 0.00026) | §5 |

---

## 1. A0

- `HANDOFF_AP_INTEGRATED_PLAN_2026-09-12.md` copied into the repo root and committed.
- Commit `3781c0232`: STEP71 module + 29 tests + report, STEP70/71/72 handoffs, `LITERATURE_AP.md`,
  `literature_ap.bib`, `AP_PLAN_SHARPENED_2026-09-12.md`, the integrated plan.
- Coupled-execution code: handoff written by a subagent in the fork. **Correction of my own STEP72-day
  statement** ("CPU half done, simulation half not started"): the tree holds a v1.1 revision with a
  PyBullet DIRECT backend, six trials, and a passing trial06 (6/6 fixtures, 0 violations) whose source
  manifest matches today's files; tests are 21, not 16; the never-run half is the live Isaac integration,
  blocked by missing packages in the Isaac venv, not by CUDA. A 141 MB untracked `artifacts/` directory
  in the fork is not gitignored — nothing there should be `git add -A`'d.

## 2. A1 — `RL_AP_OBS_SPEC_V1`

**The defect.** V0 paired adapter row t with ap2 row t−1 (`rl_ap_obs_spec_v0.py:116-123`) while the
online loop can only produce (perception after k−1, action k−1); no stored V0 row equalled any online
vector. V1 defines o_k = (adapter row k−1, ap2 row k−1, stop state), i.e. **same row index**.

**Files.** `scripts/rsl_rl/rl_ap_obs_spec_v1.py` (spec, `ObsV1Online`, `assemble_from_cell`);
`scripts/rsl_rl/test_obs_v1_equivalence.py`; `v5s_student_adapter.py` +3 lines (attributes
`last_b_out`, `last_r_out`, `last_src`, `last_c_hat`, pure stores); `ap1_osc.py` `--log-obs-v1`
(default off) assembling o_k at every decision including o_0 and saving `obs_v1.npz`, with the
assembler's `stop_run` cross-checked against the (p) hold counter (`vfh_run`) every step.

**Semantics fixed.** `vf_hat` 0.0 off-LIVE with `src_live` as the validity bit (the adapter gates on
LIVE, not claim, `v5s_student_adapter.py:852`); clip stays 1.5 because 1.036 is the stop's upper
gate, not a clip; `exec_over_cmd` → `wall_pass_ratio` = |wall-projected command| / |raw command| of
the previous step (`ap1_osc.py:320-336`), 1.0 when nothing was commanded (post-terminal under
first_stop_v1); two deployable fields added, `stop_hot` (the frozen (p) predicate on this perception)
and `stop_run_norm`; `FRAME_STACK = 4` declared for the Phase-C wrapper (**O1**).

**Test.**
```
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_obs_v1_equivalence.py p3_results/stage0b/k1_mixed/memory_seed12345 p3_results/stage0b/k1_mixed/circle_seed12346
```
PASS on both: online == offline with `np.array_equal` (no tolerance) on 360 × 128 rows; finite; 17-wide
with exact tiling; no denylisted array read (ast scan); V0→V1 alignment is exactly the documented
one-row shift on the action fields and identity on the perception fields; `stop_run_norm` equals a
direct recount. o_0 is not in the stored cells (no s_0 adapter row) — it is logged online from now on.

## 3. A3 — the three measurements (`p3_results/phaseA/F1|F2|F5/`)

### 3.1 F1 — the (p) stop is blind on CLEAR states, not late

Self-check PASS: 149/178/170 correct stops and 56/55/56 CLEAR-timeouts reproduce STEP69.

Classes (rev 2): late-CLEAR = fewer than 9 transitions left after the first CLEAR state; unstable = longest
CLEAR run < 10; run-broken = a hot run of 1..9 existed (the hold started and broke); stop-blind = CLEAR ≥ 10
consecutive and NEVER hot.

| driver | CLEAR-timeouts | run-broken | stop-blind | unstable | late-CLEAR | still CLEAR at s_300 | t_first_CLEAR p50 | 300 − t p50 |
|---|---|---|---|---|---|---|---|---|
| memory (D4) | 55 | **33** | 15 | 4 | 3 | 47 | 114 | 186 |
| circle | 56 | 26 | 25 | 2 | 3 | 35 | 96.5 | 203.5 |
| oracle | 56 | 31 | 22 | 3 | 0 | 39 | 102 | 198 |

Dominant failing conjunct per episode (memory; ties → earliest in the chain): `c_hat_low` 16, `vf_hat_high` 16,
**`border` 10** (the 20 px margin: the frame would have claimed but for the margin), `fk_blocked` 8,
`vf_hat_low` 4, all-hot 1. Pooled over CLEAR states (memory, 7,650): `vf_hat_high` 2,285, `c_hat_low` 2,128,
`border` 1,144, `fk_blocked` 1,077, hot-in-progress 525, `vf_hat_low` 311, `c_hat_none` 180. The longest hot
run is ≤ 9 on every lost episode. **D2 reading (pre-declared rule): the time-cost hypothesis is not supported
(3/55); the lever is the stop's sensitivity** — the 1.036 upper gate, c_hat below 0.90 on visibly CLEAR frames,
and the image-border margin. The time cost stays in the reward grid as decided; F1 tells us why it will not be
the winner. (Rev 1 of this handoff reported "stop-blind 48" and "not LIVE 10": the class was "everything else"
and the border conjunct was unreachable behind the LIVE test — corrected here, §10.)

### 3.2 F2 — the inter-arm distances, escalated

10 cells carry `inter_all_min`, 27 carry `inter_arm_min`. Drive rows, `inter_all_min` (all link
pairs): min **0.059–0.112 m** per cell, p1 0.08–0.14, p50 0.25–0.26; **19.8 %** of drive env-steps below
the 0.20 m co-primary. `inter_arm_min` (link3–6): min 0.104–0.215 over the 10 cells (0.091–0.421 over all 27), 0–2.2 % below 0.20 m. `inter_all_min` is capped at 0.300 m by the fixed base/link1 pair (27 % of drive rows sit at the cap), so its p50 is not clearance. The joint-rate
CBF (the constraint that exists) is active on 77–88 % of drive env-steps, pinning 31–37 % of joints.
Verdict under the declared `r_sum = 0.10 m` (**O3**, an assumption): **the Phase-E deferral does not
stand on distances** — origins come within 6 cm. Two caveats: origin-to-origin distance is a lower
bound on surface clearance only where both links are sphere-covered at their origins, and the arrays
do not identify WHICH link pair is closest (only the minimum is logged). Escalated to the operator:
either read the sphere radii from the oscbf model and re-run with `--r-sum`, or add pair-identity
logging before deciding. The plan's premise "clearance sits near 0.40 m" is the median, not the tail.

### 3.3 F5 — localisation vs quality (pooled, 3 drivers × 3 seeds; e_p re-check ≤ 0.025 mm per cell)

| `vf_hat` band | all LIVE: n / median / p95 / P(≤20) | stable: P(≤20) | fired (p) windows |
|---|---|---|---|
| [0.90, 1.036] | 152,944 / 2.6 mm / 7.1 mm / **0.986** | 0.998 | 6,344 rows (629 + 6 stops at k = 9), P(≤20) 0.9997 |
| [0.80, 0.90) | 28,704 / 3.8 / 210 / 0.945 | 0.992 | — |
| [0.60, 0.80) | 43,449 / 5.4–7.3 / 220–252 / 0.92–0.94 | 0.992–0.993 | — |
| [0.30, 0.60) | 39,620 / 9–13 / 180–670 / 0.87–0.94 | 0.97–0.995 | — |
| [1.036, ∞) | 38,088 / 4.4 / **444** / **0.749** | 0.928 | — |

Fired windows: correct stops median 2.4 mm, p95 5.9 mm; false stops (truth vf < 0.90) median 3.0 mm,
p95 8.2 mm, all within 20 mm — a false stop under first_stop_v1 is not a bad localisation, it is a
visibility label below 0.90. The 1.036 upper gate is supported by F5 (a quarter of those rows are
> 20 mm off) even though F1 shows it costs CLEAR-state stops. 20/30 mm remain candidate bars.

## 4. A4 — `--target-source student` (coded, not run)

Substitution at `ap1_osc.py:1009-1011`: the OSC receives a point at the TRUE range along the
student's ray (rotation of `b_out` into root; `R_true` preserved), the driver's world basis from the
same bearing; non-LIVE rows use `b_out` as fed (**O4**). `--log-frame` writes `frame.npz` with the
commanded 3-D direction under both bases and `src` per step. Bars (design §3.3): LIVE-row direction
p95 ≤ 6.0°; BRIDGE/PRIOR reported; displacement, `cbf_env`, wall activity reported; paired
correct-stop/true-CLEAR with Tango against **M = 3 pp (O2, to be fixed before the cells run)**. Circle ×
3 seeds is the test; memory + oracle re-run only if adopted. Range stays privileged (the surviving caveat).

## 5. A5 — `--driver random` (coded) and the ad-hoc scorer

`ap1_common.random_heading_table(seed, N, T)`: per-env `SeedSequence([seed, 5151, env])`, prefix-stable
in T and N; `Driver("random")` reads `phi_tab[k]` every step; stuck rule not applied; `phi_random` saved
into `ap2.npz`. Test PASS (pooled KS 0.0056; per-env KS p90 0.068; pairwise correlations at the sampling
floor). `phasea_score_cells.py` scores any cell with the frozen `score_episode` and pairs with fingerprint
guards; reproduction of STEP71's headline row is exact.

## 6. Handback — GPU cells (one Isaac process at a time; `$BASE $AP2` = `run_stage0b_mixed.sh:10-15`)

```
cd /mnt/data/isaac_so_arm101
# 0. no-op gate after the edits (sweep reference, ~90-115 s)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py --outdir p3_results/phaseA/noop_check --checkpoint logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt --num-envs 128 --right-anchor-q -0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077 --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05 --mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_noop_gate.py p3_results/ap31/radial/bitid_default_seed12345 p3_results/phaseA/noop_check
# 1. A4 test cells (3): circle under the student frame, both bases logged, obs_v1 logged
for S in 12345 12346 12347; do run p3_results/phaseA/a4_student/circle_seed$S --driver circle --seed $S --target-source student --log-frame --log-obs-v1; done
# 2. A2 A/A (3) and 3. A5 random (3) -- add --target-source student to all six ONLY if A4 adopts
for R in 1 2 3; do run p3_results/phaseA/a2_aa/memory_seed12345_rep$R --driver memory --seed 12345 --log-obs-v1; done
for S in 12345 12346 12347; do run p3_results/phaseA/a5_random/random_seed$S --driver random --seed $S --log-obs-v1; done
# scoring
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_score_cells.py pair --a p3_results/phaseA/a4_student/circle_seed1234{5,6,7} --b p3_results/stage0b/k1_mixed/circle_seed1234{5,6,7} --margin 0.03 --label "A4 student - true (circle)"
```
(`run` is the launcher's function; the flags are those of `run_stage0b_mixed.sh`. If A4 adopts, six more
cells: memory and oracle × 3 seeds with `--target-source student`.)

## 7. Files

New, uncommitted: `AP_PHASE_A_DESIGN_2026-09-12.md`; `scripts/rsl_rl/{phasea_common, phasea_f1_timeout_decomposition,
phasea_f2_inter_arm, phasea_f5_localisation, phasea_score_cells, rl_ap_obs_spec_v1, test_obs_v1_equivalence,
test_random_heading_table}.py`; `p3_results/phaseA/F1|F2|F5/` (CSV, JSON, REPORT.md).
Modified, uncommitted: `scripts/rsl_rl/ap1_osc.py` (+82 −4: three flags, the random driver, the basis
branch, the o_k assembly, two saves), `scripts/rsl_rl/v5s_student_adapter.py` (+3), `scripts/rsl_rl/ap1_common.py` (+15).
Unmodified on purpose: the frozen contract files, `rescore_ap_first_stop_v1.py`, `rl_ap_obs_spec_v0.py`,
`stage0_obs_contract_test.py`, every cell.

## 8. Not done

- No GPU cell was launched: the no-op gate, A4, A2 and A5 are handed back (§6).
- The design was not judged by a panel before implementation; the post-hoc adversarial review ran (§10) but its refutation pass was refused by the session limit — the findings were adjudicated by me, each against its own reproduction.
- F2 cannot name the closest link pair from stored arrays; sphere radii not read from the oscbf model.
- `--target-source student` was not exercised in a live loop (no CPU path exists for `ap1_osc.py`);
  its only checks are `py_compile` and the diff.
- Phase B (pre-registration) is not written; its inputs from F1/F2/F5 are in §3.

## 9. Retractions and corrections recorded

- **Mine, STEP72-day**: "coupled-execution code: CPU half done, simulation half not started" — REFUTED by
  the shelving handoff (§1): PyBullet trials exist and pass; the Isaac integration is the unrun half.
- **`AP_PLAN_SHARPENED` §2 A4 bar "p95 < 5.95°, expected 0.13–0.5°"** — the critic's offline
  pre-measurement gives 20–44° over all rows (BRIDGE/PRIOR) and 2.6–4.6° on LIVE rows; 5.95° is STEP27's
  applied-noise MEAN (p95 21°), not a tolerance. The bar is re-declared as LIVE-scoped p95 ≤ 6.0°.
- **`AP_PLAN_SHARPENED` §2 / brief: "in the AP distribution the right arm is static and clearance sits
  near 0.40 m"** — the median, not the tail: origins come within 6–11 cm in every k1_mixed cell (F2).
- **Brief's D2 framing "if RL's advantage is reaching clarity early enough for the 10-frame hold"** —
  F1: only 3 of 55 lost D4 episodes are late-CLEAR; 48 are stop-blind.
- **Mine, rev 1 of this handoff**: "stop-blind 48/55" — the coded class was "everything else"; under the
  design's own definition (never hot) it is 15, with 33 run-broken. "not LIVE 10 episodes" hid that 1,111 of
  memory's 1,324 not-LIVE CLEAR states fail only the 20 px border margin. "`inter_arm_min` min 0.059" was
  `inter_all_min`'s number. "obs_v1.npz has T+1 rows" was false in rev 1's code (T rows); o_T is now appended.
  "online == offline bit-identical" over-claimed: the CPU test compares the same function on the same arrays.

## 10. The adversarial review (2026-09-13) and what it changed

Five reviewers (no-op/A4 correctness, obs-V1, F1, F2/F5, A5/scorer) with independent re-derivations; the
refutation pass was refused by the session limit, so I adjudicated. Every F1/F2/F5 headline number reproduced
exactly from the raw arrays plus the frozen scorer; the diff is no-op safe on the sweep reference and the
legacy ap2 path (traced statement by statement); A4's frames are correct (b_out, p_cam_pre, Rm_pre share the
optical frame; R0 untouched). Confirmed defects and fixes, all applied and re-run:

| # | file | defect | fix |
|---|---|---|---|
| 1 | `phasea_score_cells.py` | `pair` pooled repeat runs of the same scenes as independent pairs (STEP71's error) | duplicate-scene guard aborts; `--allow-repeats` prints `replicate_pooling_check` |
| 2 | `phasea_score_cells.py` | `score` wrote into the cell directory | writes to `p3_results/phaseA/scores/<cell>/`; the two scratch files written into `memory_seed12345` were removed |
| 3 | `phasea_f1_*` | `border` conjunct unreachable behind the LIVE test | chain is `c_hat_none, border, c_hat_low, …`; `run_broken` class and label added; late-CLEAR boundary 9; tie rule declared |
| 4 | `phasea_f5_*` | 6 stops at k = 9 dropped from P_fired; 1.036 edge half-open | window `max(k−10, 0)`; band `[0.9, 1.036]` closed |
| 5 | `phasea_f2_*` | `inter_all_min` p50 capped at 0.300 m by a fixed pair, unstated | caveat + `max`/`frac_at_0.300_cap` columns |
| 6 | `ap1_osc.py` | `v_real` decomposed about the student ray under `--target-source student` | decomposed about the true ray always |
| 7 | `ap1_osc.py` | `--log-obs-v1` with a non-diag spec crashed after the env was built; stop-run cross-check silently skipped under non-frozen stop flags | argument-time abort; loud warning + `stop_run_checked=False` |
| 8 | `ap1_osc.py` / design | obs_v1.npz had T rows, design said T+1 | o_T appended after the loop; online X[1:] == offline X |
| 9 | `test_obs_v1_equivalence.py` | online==offline was f(x)==f(x); `stop_hot` had no independent oracle; ast-scan claim false | checks `obs_v1.npz` when present; raw-array oracle with the frozen constants written in the test; scan covers `_row`/`step` |
| 10 | `test_random_heading_table.py` | documented bar not the implemented one; no power against a shifted shared stream | bars documented; distinctness + lag cross-correlation checks |
| 11 | `phasea_score_cells.py` | NI decision printed without `interval_agrees` | asserted |

Not changed: o_0 may carry `claim = 1` with `claim_run_norm = 0` (documented in the spec as the one-off it
is, rather than fabricating a run counter).
