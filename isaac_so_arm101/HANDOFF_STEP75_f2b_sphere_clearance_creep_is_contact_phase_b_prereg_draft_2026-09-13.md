# STEP75 — F2 resolved from the real OSCBF sphere model (the benchmark penetrates, the right-arm creep is that contact), G1 corrected, and the Phase B pre-registration drafted for the operator's one review

**2026-09-13, `dev/hw-mainset`, on `3781c0232` + uncommitted Phase A files.** CPU only. No Isaac, no cell, no training,
no PPO build. **Nothing committed.** Executes the operator's 2026-09-13 instruction: fix G1, freeze O1 = 4, do not open
the A4 follow-up, resolve O3/F2 from the actual OSCBF sphere radii and closest link pairs, then write Phase B and stop
before Phase C.

---

## 0. The verdict in one table

| item | instruction | answer | where |
|---|---|---|---|
| G1 | gates are circle AND random-direction; D4/oracle reference only | **STEP74 rev 1 mis-stated G1 as "memory AND circle" — corrected** in STEP74 rev 2 §0/§4/§7, the memory note, and PHASE_B §0 | §1 |
| O1 | freeze `FRAME_STACK = 4` | recorded in PHASE_B §0/§2.1 (already the value in `rl_ap_obs_spec_v1.py`) | — |
| A4 | no support-gated follow-up now; keep the true-target frame + caveat | recorded; the mechanism stays in STEP74 §2.1; PHASE_B §7 lists it as not in scope | — |
| O3/F2 | read the actual OSCBF sphere radii, name the closest pairs; escalate only on genuine violations | **genuine violations exist**: sphere-surface penetration on 1.3–2.5 % of drive rows, 2–7 envs per cell, ALL 9 frozen cells, min −4.9 cm; closest pair **left link6 (wrist) – right link2** ≥ 90 %; FK validated to 4 µm | §2 |
| creep | (open since STEP54: "mechanism not separated") | **closed: the right-arm creep is the left wrist pushing the static right arm** through PhysX self-collision — creep starts after first penetration in 15/15 cases, never before; deeper → more (ρ −0.76) | §3 |
| Phase B | write the pre-registration from the frozen results; no PPO before review | **`PHASE_B_PREREG_2026-09-13.md` drafted** — claim, rows, namespaces, env contract, reward grid, F3, fallback rule, selection, five readings, build list; ONE operator item left open (E0 vs E1 executor, §4 below) | §4 |

---

## 1. The G1 correction

`AP_PLAN_SHARPENED_2026-09-12.md` §1 and §4 fix G1 as "RL must beat BOTH comparators independently", where the
comparators are the two UNDIRECTED rows: the blind circle (primary) and the random-direction driver (secondary, the
P2/P4 convention). D4 memory and oracle are "reference rows, never gates". STEP74 rev 1 wrote "RL must beat BOTH memory
and the circle" in its §0 and in its terminal summary. That was my misreading, not a plan change; it is retracted in
STEP74 rev 2 §7 and nowhere else was it acted on (no bar, no cell, no script depends on it).

## 2. F2b — inter-arm surface clearance from the OSCBF sphere model (`p3_results/phaseA/F2b/`, `scripts/rsl_rl/phasea_f2b_sphere_clearance.py`)

**Method.** F2 could only read origin-to-origin distances. F2b re-runs the geometry from the stored joint states of
BOTH arms (`per_env.npz` `q_left`, `q_right`, every step) through the sphere model the coupled executor would enforce:
`oscbf.core.manipulator.load_piper` dense spheres (17 per arm: 1/3/3/1/2/7 on links 1–6, link6 = 2 wrist spheres of
7.2 cm + 5 camera-bar spheres of 2.2 cm), right arm `zed_mirrored=True` as in `dual_policy_deploy.py:472-475`, margin
0.03 m (`dual_config.INTER_ARM_SAFETY_MARGIN`), the Isaac `dual_piper.urdf` base offsets (left y = +0.15, right
y = −0.15; the two URDFs' joint origins for joints 1–6 are identical, checked line by line). Runs in the `oscbf` conda
env (jax is not in the Isaac venv), ~20 s per cell on CPU.

**Validation.** The link3–6 origin minimum recomputed from this FK equals the stored Isaac `inter_arm_min` to
**≤ 4.2e-6 m on every one of the 18 cells** — the offsets, frames, joint order and both arms' q are mapped correctly.

**Result, drive rows (`amp > 0`), the 9 frozen k1_mixed cells:**

| quantity | value |
|---|---|
| surface penetration (surf = d − rL − rR < 0) | 1.3–2.5 % of drive rows per cell; **39 of 1,152 envs** (2–7 per cell); min −1.7 to −4.9 cm |
| barrier would be active (surf < 0.03) | 3.6–5.6 % of drive rows; 8–13 envs per cell |
| closest pair when active | **L6–R2** 886–1,418 rows per cell; L6–R3 up to 290; nothing else |
| without the fictive camera-bar spheres | 7,714 of 8,561 penetration rows remain (the Isaac right arm has no camera bar; the wrist spheres alone penetrate) |
| A5 random cells | 0.9–2.1 %; A4 student cells 1.7–2.8 %; the three A2 repeats identical (457 rows, envs 58/83) |
| which envs | the same under every driver: 58, 83 (seed 12345), 71, 127 (12346), 72, 112, 122 (12347). **Envs 58, 112, 122 penetrate at step 0**: the wall-adjacent start sampler (STEP65 item B) admits starts with the left wrist inside the right upper arm's sphere |

**Pre-declared reading (the operator's rule):** the executor escalation fires. Caveat stated in the script header:
sphere penetration is the executor's own definition of a violation and is conservative for the meshes (surf > 0 proves
no contact; surf < 0 does not prove it). §3 supplies the physical corroboration.

## 3. The right-arm creep is contact (`F2b/REPORT_creep.md`)

Isaac's articulation has `enabled_self_collisions=True` and `activate_contact_sensors=False`, so a left–right contact
is resolved by PhysX moving the static right arm, and nothing logs it as a contact. Per env (1,152), drift = max
|q_right − q_right(step 20)|:

| class (min surf on drive rows) | envs | drift p90 | max | frac > 0.015 rad |
|---|---|---|---|---|
| penetrating | 39 | 0.037 | 0.057 | **0.28** |
| active, not penetrating | 52 | 0.009 | 0.052 | 0.04 |
| clear | 1,061 | 0.006 | 0.024 | 0.005 |

- Mann–Whitney penetrating > clear p = 1.1e-4; active-not-penetrating vs clear p = 0.17 (spheres over-cover: contact
  starts inside the penetration zone).
- **Onset order in every penetrating env with drift > 0.005 rad (15/15): creep begins 9–225 steps AFTER the first
  penetration step, never before.** Env 58: penetration at step 0, creep at 23; env 83: 9 → 66–82; env 71: 8 → 31–33.
- Spearman(min surf, drift) among penetrating envs −0.76, p 2e-8.
- Residual: 5 of the 18 envs with drift > 0.015 are clear under the sphere model (envs 8, 91, 127; min surf 0.04–0.16 m);
  a body outside the sphere model or a table contact are the candidates. Not chased here.

This closes the STEP54/STEP73 item "creep bounded at 0.059 rad, mechanism not separated" for 13 of 18 envs, without
contact sensors. The `right-arm-static-hold` note's "residual creep 0.015 rad on ~1/8 envs, mechanism open" is
superseded for those envs.

## 4. Phase B — `PHASE_B_PREREG_2026-09-13.md` (draft, for the one review)

What it fixes: the claim and G1 (§1); the frozen rows under E0 (§1.1); three seed namespaces with the validation pool
at scene seeds 22345/6/7 and a fingerprint-disjointness test (§1.2); how F1/F5/F2b/A4 enter (§2); the environment
contract — action = unit tangent direction at A = 0.30 (identical semantics to the comparators; magnitude control is a
registered follow-up, not this experiment), the (p) stop terminates every row, A/B/C, STALL dropped, async resets,
scaffolded critic, the loophole clause verbatim, PPO = v5-S standard verbatim, training length I fixed by F3 before the
grid (§4); the reward grid w_dense {0, 1, 5} × w_time {0, 1/300}, false-stop pinned NEUTRAL, 18 policies (§5.1); F3
(§5.2); the fallback reduction rule — time-cost axis first, then w_dense = 5, seeds never below 3 (§5.3); validation
selection by median-over-seeds, benchmark once, policy A/A (§5.4); the readouts and the five readings (§6); what is
out of scope (§7); the Phase C build list (§9).

**The one open item, §3: E0 vs E1.** F2b fired the operator's rule. Two branches are pre-registered so the choice does
not reopen the document:
- **E0** keep the frozen executor; report every policy's penetration and creep beside the circle's; flag at 2×.
- **E1 (recommended)** add ONE CBF row on the left arm — the sphere-surface clearance against the STATIC right arm,
  same sphere model, same 0.03 m margin — then re-measure circle, random, memory, oracle, the A/A control and F2b under
  E1 (12 cells + 3 A/A, ≈ 25 min GPU, no training) and replace §1.1 by amendment. The fully coupled executor with a
  yielding right arm stays Phase E. Reason: under E0 a policy is rewarded for pushing the right arm out of its way, and
  that transfers to hardware as a collision; under E1 the policy and every comparator share an executor that cannot
  reach the right arm, and the claim stays one-axis.

Choices I made in the draft that the operator may overrule at the review (each is marked in the document): the
validation seeds; `train_scene_seed` formula; the reward magnitudes (1.0 / 5.0 / 1/300); the I rule (≤ 3 h per
policy-seed, ≥ 400 iterations, multiple of 100); the 60 h grid budget; frame-stack fill at reset = repeat o_0; the E0
penetration flag at 2×; the 2× / ≥ 5-seed escalation.

## 5. Files

New, uncommitted: `PHASE_B_PREREG_2026-09-13.md`; `scripts/rsl_rl/phasea_f2b_sphere_clearance.py`;
`p3_results/phaseA/F2b/{REPORT.md, REPORT_creep.md, summary.json, <pool>__<cell>.npz × 18}`; this handoff.
Modified: `HANDOFF_STEP74_*` (rev 2: G1 corrected, §7 retraction). Memory: `phase-a-cells-result` (G1 line fixed),
new `right-arm-creep-is-contact`. Nothing in the frozen contracts, the executor, the cells, or `ap1_osc.py` was touched.

## 6. Not done

- Phase C is not started: no task registration, no PPO cfg, no `--driver policy`, no E1 CBF row, no torch port of the
  sphere FK, no comparator re-measurement. All wait for the operator's review and the E0/E1 choice.
- The 5 unexplained creep envs (8, 91, 127) and the start sampler's admission of penetrating starts (a Phase C item under
  E1: the sampler should reject a start with surf < 0, else E1's barrier is active at step 0 on those envs).
- `stage0_obs_table.py` has not been re-run on k1_mixed for the observation-shift reference (a Phase C deliverable).

## 7. Retractions and corrections recorded

- **Mine, STEP74 rev 1:** "G1: RL must beat BOTH memory and the circle" — wrong; the gates are circle AND random
  (§1).
- **STEP73 §3.2 / F2's `r_sum = 0.10 m` assumption** — superseded: the actual radii are 3.6–7.2 cm per sphere, and the
  binding pair is a 7.2 cm wrist sphere against a 4.9 cm upper-arm sphere (r_sum 0.121 m). F2's "origins come within
  6–11 cm" stands and now has a surface: −4.9 cm.
- **STEP54 / `right-arm-static-hold` memory: "residual creep 0.015 rad on ~1/8 envs, mechanism open"** — the large
  creep (> 0.015 rad) is contact in 13 of 18 envs; the mechanism is no longer open for those.

## 8. Reproduce

```
cd /mnt/data/isaac_so_arm101
source /mnt/data/miniconda3/etc/profile.d/conda.sh && conda activate oscbf
python -u scripts/rsl_rl/phasea_f2b_sphere_clearance.py p3_results/stage0b/k1_mixed/{circle,memory,oracle}_seed1234{5,6,7} \
  p3_results/phaseA/a5_random/random_seed1234{5,6,7} p3_results/phaseA/a2_aa/memory_seed12345_rep{1,2,3} p3_results/phaseA/a4_student/circle_seed1234{5,6,7}
# the creep association (Isaac venv): the snippet in F2b/REPORT_creep.md's header reads F2b/*.npz + per_env.npz
```
