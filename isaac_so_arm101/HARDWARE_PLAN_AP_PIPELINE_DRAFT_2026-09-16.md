# Hardware plan — the AP pipeline on the dual-Piper rig (DRAFT v0, 2026-09-16 22:20; to be finalised with the operator after D2-2b)

**Status line:** D2-2b CONFIRMED 2026-09-16 22:38 on the promotion pool 62345/62346/62348 — reach_success 290/384 vs 193/384 (+97, Tango95
[+0.212, +0.298]), reach-given-latch 0.973 (verified return 0.970, search stop 0.975), amendment-5 vetoes clear → **PIPELINE CLOSED on the
vel15 plant** (HANDOFF_STEP109). This plan is the next document; §7 lists what is owed before it is final.

## 0. What is being deployed, in one paragraph
Find a good viewpoint (v5-S searcher driven by the circle driver on the student's `vf_hat`, 30 s budget), accept it (`acceptance_v2`: claim ∧
0.90 ≤ vf_hat ≤ 1.2 for 10 consecutive decisions), or — on timeout — remember the best one (top-3 `c_hat` claim frames in the envelope, most
recent), return to it (joint-space ramp), verify it (`usable_view_v2`: claim ∧ vf_hat ≤ 1.2, 10 consecutive), latch the estimate (mean of the
last 10 `p_est_root`), then reach (v5-R, J5-clipped joint targets, success = link6 within 3 cm held 1 s). **In sim, on the vel15 line,
290/384 scenes complete the chain on the promotion pool (288/384 on the dev pool); the verified return delivers a reacher-grade estimate at
98/101 = 0.970, the same rate as a search stop (0.975); the reacher itself loses ~2 %. The loss is upstream: 86/94 failures never latched.**

## 1. Two lines, one statement
Everything from the AP negative result (Phase D V-HALT, Tier 1, the driver comparators, the 0.15 comparator rows) lives on the **0.15 rad/s
left-arm plant**, frozen at tag `d2-usable-view-v2-closed-2026-09-16`. The end-to-end number lives on the **vel15 plant** (left arm 1.5
rad/s; right arm unchanged at 0.15, the plant v5-R was trained on), with its own comparators (circle 168 / random 140, STEP107). Both are
valid; they are not the same experiment, and no number crosses the line.

## 2. Deployment schedule = event-driven; the sim schedule was an experimental control
The sim chain fixed every env on one clock (300 search + 400 return + 30 settle + 60 verify, reach at decision 790) so the paired D2-vs-OFF
comparison gave both arms the same 600-decision reach window. That idle (10–20 s per episode) is not part of the method. On hardware:
- SEARCH: stop the moment `acceptance_v2` fires → latch → REACH immediately. Timeout at 30 s.
- RETURN (timeout only): ramp to `q_best` at ≤ 0.15 rad/s per joint; **end when max|dq| ≤ 0.02 rad** (sim: 2.9 s typical), cap 13.3 s.
- SETTLE 1 s; VERIFY: `usable_view_v2` hold of 10 consecutive decisions, cap 2 s; fire → latch → REACH. No fire → episode fails (no re-search
  in v1; a second search is a later item).
- REACH: v5-R until success or a 20 s cap (sim: 12 s at the 0.15 clamp; every sim success by decision 396 = 13 s).
Registered numbers are unaffected: the same rules, the same estimates, only the idle is removed.

## 3. Component map (sim artefact → hardware element)
| stage | sim artefact (frozen) | hardware element | status |
|---|---|---|---|
| searcher | v5-S `model_399.pt` (standard, 2026-08-29) | left arm (can1, camera arm) via the deployment bridge at 0.15 rad/s | policy validated in sim only |
| perception | student manifest (perception spec v1, `student-gate-base-rd1d-diag`) at 154×112 | ZED on the left wrist, `camera_source.py` | intrinsics resolved (fx 183.23 @480×270); hand-eye NEVER run |
| adapter / latch | `v5s_student_adapter.py` (latch_n 10, latch_dr 10 mm, base mode) | same code, real frames | release gate on live moving frames 0.99 with the 20-px border (STEP39) |
| stop / verify | `AP_EPISODE_CONTRACT_acceptance_v2.json`, `AP_EPISODE_CONTRACT_usable_view_v2.json` | same JSON, same replay convention | contracts govern the handover after D2-2b |
| BEST store / return | `ap1_osc.py --best-return best` (amendment-2 envelope filter) | joint-space ramp on the real left arm | needs the real envelope (CBF `joint_limit_factor` 0.9) |
| reacher | v5-R `model_1499.pt` (j5clip) | right arm (can0), J5-clipped joint targets through the bridge | first live run post-fixes never happened (v3 stack) |
| clearance | OSCBF sphere model (`inter_arm_min`), right bracket `zed_mirrored=True` | same CBF live | ran live 3000 steps, 0 collision frames (dual filtered demo) |

## 4. Hardware pre-conditions (all known, none new)
1. **CAN udev rule** — still not installed; can1 = left/camera, can0 = right/reach; `--can-port canN` bypasses serial resolution.
2. **Encoder-zeros fault** — OPEN: `reset_arm()` from STANDBY zeroes feedback 3/4; start every session from TEACH_MODE or CAN_COMMAND, hold an
   arm by hand through one reset as the next experiment before any autonomous run.
3. **j6 zero** — fw-1.6 procedure (`ZERO_SET_FINDINGS.md`, `zero_j6.py`); a stale zero replays perfectly in the kinematic preview and faults live.
4. **Hand-eye** — `collect_handeye.py` live capture never run; the ZED mount pitch fix is in the URDF, the physical mount is unmeasured; the
   FOV cone (55° circular) covers 75 % of the real 52.7°×37.3° frustum — log the rectangle beside the cone.
5. **Base separation** 0.32 m measured vs 0.30 m trained — the right-arm obs uses the raw link origin; the dual_arm scripts carry 0.32.
6. **Targets and ground truth** — the reach success needs the true target: a measured fixture or the ArUco (150 mm print, C2 decision).

## 5. Gates before the first autonomous episode (dry → hold → live, each recorded)
G1 wiring: `mirror_dual_in_sim` read-only; G2 static hold both arms at HOME/REST with the compensated command, 3 s settle, creep < 0.02 rad;
G3 student on live frames at REST: claim precision on a moving-arm sequence ≥ 0.98 with the border margin; G4 searcher in record/replay
preview (kinematic) then live with the CBF, no reach; G5 return ramp live to a stored pose, |dq| ≤ 0.02; G6 reach live to a measured target
from a hand-written latch (no perception), 3 cm; G7 the chain, 1 episode, operator on the e-stop. Abort gates as in v3: track error, deflection,
inter-arm clearance, joint-limit factor 0.9.

## 6. What to measure (per episode, same fields as sim)
stop_k / timeout, best row + c_hat, return |dq| and time, verify fire + latch estimate, reach time, end error vs ground truth, `inter_arm_min`,
aborts. Success on hardware = the sim criterion (3 cm held 1 s). Report as counts on N episodes with the same Tango interval; no pooling with sim.

## 7. Experiments still owed BEFORE this plan is final (order as agreed 22:10)
- The 25 %: the store rule (single-claim peaks) and the FK mask over-refusal — both measured, both unrun, both pre-registered next.
- Right-arm velocity limit 0.15 → 1.5 on the vel15 line (own pre-registration: clamp-binds mechanism check, primary reach success, overshoot
  readout). If it holds, the 12 s approach is a plant artefact and §2's caps shrink — do it before finalising §2.
- U-stop confirmation under vel15; the V-HALT replication question.
