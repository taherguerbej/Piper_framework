# CONTRIBUTIONS — in the order the evidence supports them (W4 draft, 2026-09-30; every number → RESULTS_REGISTER.md row)

Phrasing rule (STEP72 literature extraction): "not reported in the papers retrieved", never "first". Each contribution names the limitation
that bounds it (LIMITATIONS.md), because the pair is what the record supports.

## (i) An executor contract with executed-vs-commanded feedback for viewpoint motion under a certified dual-arm barrier
The AP executor (o) exposes what the OSC/CBF stack actually executed against what the driver commanded (`exec/cmd` ratio, wall-aware
feasibility map, range barrier as a BOUND not a setpoint), so that a viewpoint policy is scored on realised motion. Evidence: E2 (the barrier
lets the range ride the band edge: 89/76/81 envs below 0.95 r₀ at A = 0), E3 (the oracle is wall-blocked 13 %; every driver is bounded by the
budget and the executor, not the cue), the executor contract committed alone (`c4195b7ae`). Bounded by H6: the pointing direction in the
tangent frame is still PRIVILEGED (the student frame was rejected, E11); and by H12 (simulation only).

## (ii) A calibrated stop, and the finding that the loss is in the acceptance layer
`first_stop_v1` → `acceptance_v2`: the stop rule was audited (E7), its paired statistic repaired (E9), its A/A floor measured on both plants
(E10 ±2.91 pp; E23 ±1/128; F7 0/768), and the clear→stop cross-tab showed that when the camera reaches a clear view the ACCEPTANCE layer
refuses it 7–19× more often than fixation fails (E18). The one fixable acceptance lever was pre-registered, sized offline and CONFIRMED on a
fresh pool (+5.73 pp [+3.61, +8.60], E20) and adopted (E22). Bounded by H14 (the perception path is not bit-reproducible; every effect is
read against a measured floor) and by the plant caveat (E22 was measured on the 0.15 plant; its vel15 counterpart is F3/F9 — 168 vs 145).

## (iii) A pre-registered negative result with a mechanism: RL on deployable target-only observations does not beat undirected exploration
Phase D (`wd1_wt0`, three seeds, 2000 iterations each, one axis) against two undirected comparators under a frozen contract, with the halt
rule written before the numbers: 156 / 161 / 153 vs circle 161 and random 148, all six Tango lower bounds ≤ 0 (E14). The mechanism was
measured, corrected once (G20), and then tested: the cue is readable over 1 s but not at the actor's 100 ms window (E16); a 30-step memory on
the estimated cue is a real effect over a 3-step one (+3.65 pp) yet still does not beat the blind circle (E17); and the acceptance cross-tab
(E18) locates the remaining headroom outside the driver. Four trained policies converge to four different heading rules and one outcome (E13).
Bounded by H13 (the 0.15 plant was later shown defective; its replication on the faithful plant, F10, was never completed, so the result is untested there) and H10
(seeds 1–2 withdrawn).

## (iv) A closed find → remember → return → verify → reach pipeline with a verified return that is reacher-grade
D2 (E24/E25) + D2-2 on the faithful plant: reach_success 290/384 vs 193/384 in place (+97 scenes, [+0.212, +0.298]) on a pool never used
before; reach-given-latch 0.973; the return that is VERIFIED by `usable_view_v2` reaches at 0.970 vs 0.975 for a stop-latched search — the
number that justifies the memory step (F6). Losses are upstream: 86 of the 94 non-completing scenes never latched. Bounded by H9 (U-stop
never confirmed; the store rule never built), H8 (3 cm success, no grasp tolerance), and the plant history (F1: the pipeline is closed on
vel15 only; the 0.15 line's D2 numbers are E24/E25 and are never pooled with F6).

## (v) A frozen perception specification with a failing-verified regression guard
PERCEPTION_SPEC_V1 pins the deployed `student_predict` source by hash and replays 1,800 fixed frames bit-identically (A15); the guard was
shown to FAIL on drift before it was trusted. Upstream: the output contract OC-1 (A8: Gc1 1.0000 / 1.0000 / 0.9960 with zero PARTIAL+HIDDEN
leaks), the LD-1 label fix (A9/A10), the leaf-retrained student adopted for AP with D1d (A12/A14). Bounded by H3/H4 (pilot-sized training
sets; no final student), H11 (disc leaves), and A16 (the 0.98 precision bar is not met by the mask-aware fix on the keypoint route).

## (vi) A method: pre-registration before compute, paired per-scene statistics against a measured floor, and a retraction register
Every comparison in E–F cites a pre-registration committed alone before its cells ran; every effect is paired per scene (Tango) and read
against an A/A floor measured on the same pool and plant; 37 retractions and corrections are on the record with the step that made each
(register §G), including the statistical instrument itself (E9) and the plant (F1). Not a claim about novelty — a claim about what the
numbers in this thesis are allowed to mean.

## What is NOT claimed
Hardware performance of any kind (H1); hand-eye calibration (H2); a learned viewpoint policy that helps (iii is negative); generality beyond
K ≤ 6 leaves, one target, one rig (H7); that the negative result is plant-independent: its vel15 replication (F10) was never completed (H10/H13).
