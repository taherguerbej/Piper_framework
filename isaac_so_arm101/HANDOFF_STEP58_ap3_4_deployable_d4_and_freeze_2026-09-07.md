# STEP 58 — AP-3.4: the deployable D4 number, and the perception spec v1 freeze.
# Pre-registration written BEFORE any cell ran.

Branch `dev/hw-mainset`, REST, A_max = 0.30, K = 3, joint hold + hysteresis, w_r = 1, a3 not emitted,
(p) = claim gate + upper gate 1.036. No policy trained, no student retrained.

## A.0 PRE-REGISTERED READING (recorded before the cells)

Three cells: D4 memory driver under **(p)'s exact stop configuration** — the same one item 6's deployable
planner row used (`--stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat`, joint hold + hysteresis,
`student-gate-base-rd1d-diag`). Scored by `aggregate_ap3_f.pooled` verbatim, same 72–73 PARTIAL pool,
TRUE exit, (c) residual (0.138 at 14 cm) subtracted. **A/A band on that pool: ±2 envs = ±0.028 raw.**

- **If D4 deployable lands within ±0.028 raw of the planner's deployable 0.542**: on this scene at this
  difficulty a learned driver has **no measurable room**, and Stage 1's justification must come from
  elsewhere — harder K, or the 0.071 stop residual. Say so plainly; do not train into noise.
- **If D4 deployable falls clearly below 0.542**: the planner-over-heuristic margin is real under
  deployable conditions and Stage 1 has a target.

Also reported per row: stops-at-truly-CLEAR and never-stopped, so any success difference can be
attributed to **driving** versus **stopping**.

Comparators, all on the same pool: planner privileged 0.603 raw / 0.699 of reachable; planner deployable
0.542 / 0.628; D4 privileged 0.575 raw / 0.667 of reachable (STEP51, privileged stop).

---

# RESULTS

## A — the deployable D4, and the four rows on equal footing

Three cells, `--driver memory` under (p)'s exact stop. The recorded `ap2` config is **identical across the
three seeds and identical to item 6's deployable planner row** — `stop_rule vf_hat`, `stop_gate claim`,
`stop_vf_hat 0.90`, `stop_vf_hat_max 1.036`, `stop_hold 10`, `post_stop_hold joint`, `reenter_vf_hat 0.80`,
`reenter_hold 10`, `drive_steps 300`, `horizon 150`, `leaf_k 3` — and all four rows ran
`student-gate-base-rd1d-diag`. Seeds 12345/12346 completed 21:47–21:48, seed 12347 at 21:56, same script.
Scored by `aggregate_ap3_f.pooled` **verbatim**, TRUE exit, (c)'s 14 cm residual (0.138) subtracted.

| row | stop | PARTIAL | success@150 | **success@300 raw** | **of reachable@300** | stops at truly CLEAR | never stopped | exec/cmd |
|---|---|---|---|---|---|---|---|---|
| planner privileged | privileged | 73 | 0.425 (31) | **0.603** (44) | **0.699** | 0.956 (45) | 28 | 0.793 |
| planner deployable | (p) | 72 | 0.403 (29) | **0.542** (39) | **0.628** | 0.810 (42) | 30 | 0.781 |
| D4 memory privileged | privileged | 73 | 0.342 (25) | **0.562** (41) | **0.652** | 0.884 (43) | 30 | 0.804 |
| **D4 memory deployable** | **(p)** | 72 | 0.278 (20) | **0.514** (37) | **0.596** | 0.738 (42) | 30 | 0.795 |

**THE PRE-REGISTERED READING, APPLIED.** D4 deployable **0.514 (37/72)** vs planner deployable
**0.542 (39/72)**: Δ = **−2 envs = −0.028 raw**, and the pre-registered A/A band is **±2 envs = ±0.028**.
That is **WITHIN one A/A band — exactly on its edge**. By the rule written before the cells ran:

> on this scene at this difficulty a learned driver has **no measurable room**, and Stage 1's
> justification must come from elsewhere (harder K, or the 0.071 stop residual) — say so plainly
> rather than training into noise.

The margin is not resolved by this measurement in either direction. It is not evidence of a real
planner-over-heuristic margin, and it is not evidence of equality either; it is exactly the size of the
noise floor the band was pre-registered at.

**Driving versus stopping.** The two deployable rows stop the *same amount*: 42 stops, 30 never-stopped,
in both. So the 2-env success difference is **not** one driver stopping more often than the other. What
differs is stop *quality* — stops at truly CLEAR 0.810 (34) for the planner against 0.738 (31) for D4 —
and the drive itself: at the 150-step horizon the gap is wider (0.403 vs 0.278, 9 envs) than at 300
(2 envs), i.e. **the planner is faster, not ultimately better**, and the memory heuristic catches up when
given twice the budget. The stop is common to both rows and cannot explain a difference between them.

### RETRACTION carried in from STEP57 §6

STEP57 §6 wrote "**D4 gap: planner 0.603 raw vs D4 memory 0.575** (STEP51, same pool) = +0.028, exactly
one A/A band". **0.575 is D5, the greedy ORACLE** (`p3_results/ap3/f_ceiling.json`: D5 42/73 = 0.5753,
D4 41/73 = 0.5616). D4 memory privileged is **0.562**. The privileged planner–D4 gap is therefore
**3 envs (+0.041), outside the band**, not one band. This step's brief inherited the same figure and it is
corrected here. Nothing else in STEP57 depends on it: the stop numbers, the re-priced ceiling, and (p)'s
re-pin are all independent of which driver 0.575 belonged to.

### The qualification that must travel with this table

**All four rows DRIVE on the privileged analytic `visible_fraction`** (`ap1_osc.Driver` docstring; the AP2
loop passes `vf_prev = LOG["vf"][-1]`, the rendered label). "Deployable" in these row labels means a
**deployable STOP**, not a deployable driver. A Stage 1 policy trained on the deployable observation
fields is a strictly harder problem than any row above, and none of these four numbers is its ceiling.

Artefacts: `p3_results/ap34/d4.{md,json}`, cells under `p3_results/ap34/d4/`, aggregator
`scripts/rsl_rl/aggregate_ap34_d4.py`.

**My own error this step:** the aggregator's first version compared D4 against the *rounded literal* 0.542
from the handoff rather than the pooled value, which put |Δ| at 0.0281 and printed "CLEARLY BELOW" — a
verdict decided by rounding. It now compares pool to pool and reports the difference in **envs**, the
primitive the band is actually defined in. The corrected reading is WITHIN the band.

## B — perception spec v1, FROZEN

### B.2 The adoption decision

**`STUDENT_CKPT_RETRAINED` IS the frozen AP network.** sha256
`c6dec4dc81217bfe017eb50b84e55e39fac80dbbd36df2ee3638b01d18b81de5`.

- **Scope in**: the AP path and the AP gate on `dev/hw-mainset`. Every AP number in STEP45–58 was measured
  on it; unadopted, none of them describes a reproducible system.
- **Scope out**: `freeze/sim-v1` keeps `STUDENT_CKPT` (`phaseC_seed20260902`) and `mask_aware=False`,
  unchanged, byte for byte.

This closes STEP47's "CANDIDATE, adopted nowhere".

### B.3 The manifest — `PERCEPTION_SPEC_V1.json`

**Generated from source by `scripts/rsl_rl/perception_spec_v1.py`, never hand-typed**, so it cannot drift
silently; run with no argument it re-reads every field and diffs against the frozen file. Carries the
checkpoint sha256, all 18 `AdapterSpec` fields, `T_NONE`/`T_RANGE`/`N_SECTOR`, the (p) stop block
(`stop_gate`, `stop_vf_hat`, `stop_vf_hat_max`, `stop_hold`, denominator, gate, horizon rule), the hold and
hysteresis block, the executor block (`A_max`, `w_radial`/`w_tangential`, `rho`, `lam`, `klim`,
`QDOT_MAX`, `kp`, `wmax`, band guard, projection), the scene, and the measured numbers.

**`vf_hat_bias` is 1.0, not the 0.9899 the brief names.** The adopted spec `student-gate-base-rd1d-diag`
takes the dataclass default 1.0 because **the adopted denominator is the LIVE one**. 0.9899 is the
out-of-sample bias of `student-gate-base-rd1d-diag-tracked` / `-perenv`, which were AP-3.1 item 2 and
AP-3.2 arm 3 and were **not adopted**. Writing 0.9899 into this freeze would name a spec that no AP number
was measured on. The manifest records both, with this reason.

### B.4 The offline contract test — PASS, bit-identical

`scripts/rsl_rl/perception_contract_test.py`, no Isaac, no GPU sim. **1,800 fixed frames**: STEP45's
K3 / K6 / K10 / sphere renders (300 each) + 600 LD-1 pilot frames.

| output | K3 | K6 | K10 | sphere | pilot |
|---|---|---|---|---|---|
| c_hat median | 0.9992 | 0.9888 | 0.9163 | 0.9998 | 0.9996 |
| live | 287 | 272 | 262 | 238 | 432 |
| **claims** | **254** | **215** | **154** | 191 | 369 |
| vf_hat median | 0.9459 | 0.9286 | 0.8404 | 0.9524 | 0.9513 |

**Reproduction: max |Δ| = 0.000e+00 on all eight pinned outputs** (`u`, `v`, `c_hat`, `claim`, `live`,
`n_red`, `n_fp_hat`, `vf_hat`) — bit-identical, not merely inside tolerance. Stated tolerance is 1e-5
absolute on floats with NaN patterns exact; counts and gates exact; five hashes exact.

Two design points worth keeping:
1. **It runs the DEPLOYED forward pass, not a copy.** `v5s_student_adapter` cannot be imported without a
   live SimulationApp, so `student_predict`'s **source text** is extracted by AST, exec'd, and its sha256
   pinned. `p4_phase_c.predict_c` is deliberately NOT used: D1d (`mask_aware=True`) leaves `u`, `v`,
   `c_hat` bit-identical but **moves `z`**, hence `point_cam`, `n_fp_hat` and `vf_hat` — `predict_c` is
   not the deployed route for the point. `n_red`/`n_fp_hat` call `ap1_common.red_mask_t`/`vf_perenv`
   directly (the real functions), also hash-pinned.
2. **It was verified to FAIL, not just to pass.** Three deliberate drifts, each restored:
   - a spec field moved (`claim_border_px` 20 → 19) → caught on the manifest hash;
   - the deployed forward pass edited by one comment → caught on `student_predict_sha256`;
   - `T_RANGE` 0.90 → 0.85 → caught on the hash **and** on flipped claims in all five sets
     (2/300, 8/300, 10/300, 4/300, 1/600).
   Restored, the check passes and the adapter diff is byte-identical to before.

Note for whoever regenerates the manifest: `perception_spec_v1.py --write` changes `manifest_sha256`, so
the contract reference must be re-pinned in the same breath. That coupling is deliberate — a spec change
must be a deliberate act, not a silent one.

### B.5 The one-page spec — `PERCEPTION_SPEC_V1.md`

What RECOVER consumes (the ten observation fields with definitions and sources), the gate and why each of
its three conjuncts is there, the stop (p) including why the upper bound is 1.036, the hold and the
hysteresis, the executor contract with every gain, and the measured numbers with K = 3 attached — plus the
caveat that the four ceiling rows drive on privileged vf.

## Artefacts

| file | what |
|---|---|
| `p3_results/ap34/d4.{md,json}` + `d4/` | the four-row table and the three new cells |
| `scripts/rsl_rl/aggregate_ap34_d4.py` | the aggregator (pool-to-pool, band in envs) |
| `PERCEPTION_SPEC_V1.json` | the manifest |
| `PERCEPTION_SPEC_V1.md` | the one-page spec |
| `PERCEPTION_SPEC_V1_contract.npz` + `.json` | the pinned contract reference |
| `scripts/rsl_rl/perception_spec_v1.py` | manifest generator + drift check |
| `scripts/rsl_rl/perception_contract_test.py` | the offline contract test |

Nothing committed. No policy trained, no student retrained, `freeze/sim-v1` untouched.

## Wall-clock

GPU: 3 D4 cells × ~47 s each, 21:47:28 / 21:48:26 / 21:56:17 (two from the earlier pass, one this
session), plus Isaac startup — ~5 min of GPU in total. Everything in part B is offline; the contract test
runs the net on 1,800 frames in well under a minute. Session end-to-end ~35 min.

## Verdict, and what Stage 1's prompt must be written from

**A learned driver has no measurable room over the memory heuristic on this scene at this difficulty.**
The deployable pair differs by exactly the noise floor. Stage 1's justification has to come from one of:

1. **the 0.071 raw stop residual** (deployable 0.542 vs privileged 0.603) — the largest measured, clearly
   real gap left on the table, and it is a *stopping* problem, not a driving one;
2. **harder K** — K = 6 and K = 10 are untested against this spec, and the frozen student is measurably
   under-confident there (claims 254 → 215 → 154 of 300), so both the driver and the gate get harder;
3. **the deployable-observation gap** — every row above drives on privileged vf, so "can a policy do this
   at all from §2's fields" is unmeasured and is a different question from "can it beat D4".

What is NOT a justification: the planner-over-D4 margin under deployable conditions. It is one A/A band.
