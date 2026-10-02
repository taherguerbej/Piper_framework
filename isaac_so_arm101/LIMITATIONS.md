# LIMITATIONS — what the record does not support (W4 draft, 2026-09-30; H-rows from RESULTS_REGISTER.md)

1. **Everything is simulation.** Isaac Sim / IsaacLab, PhysX plant, rendered ZED frames, implicit PD joints. No number in this thesis was
   measured on the physical rig (H12, H1). The hardware operator package exists but carries an OPEN fault: joint feedback reads all-zero
   after `reset_arm()` from STANDBY (3 of 4 attempts), with a milder form that reports a constant fabricated pose and exits 0 (H1).
2. **Hand-eye calibration was never run.** The camera pose is the URDF nominal `T_link6_cam` throughout; the only mitigation measured is
   that the searcher's world-frame hold is flat to 20° of hand-eye error (B7). The camera intrinsics are trusted from `camera_info` (A2).
3. **The plant used for the RL negative result was later shown defective.** The 0.15 rad/s clamp on the left wrist-pitch joint (E26, F1)
   low-pass-filtered every driver's motion; the negative result (E14) and the acceptance-layer finding (E18–E22) were measured on that plant.
   The faithful plant (vel15) carries the pipeline result (F6) and the comparator rows (F3, F9); the RL replication on it
   (F10) was never completed. vel15-RL seed 0 was pre-registered (`VEL15_RL_PREREG_2026-09-17.md`; amendment 1 `0357fa609` withdrew
   seeds 1–2), built and gated (STEP113; gate (b)'s numeric bar was set after its value was seen, as STEP113 discloses), and launched
   twice without finishing: on 2026-09-17 it died at iteration 0, and on 2026-09-30 it trained 194 of 2000 iterations before the machine
   was powered off (16:34:20). No validation cell was run. **Whether the Phase-D negative result holds on the vel15 plant is therefore untested.** **0.15 and vel15 numbers are never in
   one row**; the one paired cross-plant row is the plant-effect measurement itself (F1).
4. **The pointing executor is privileged.** The tangent-frame direction the RL actor and every scripted driver command is computed from the
   TRUE target; the deployable (student) frame was rejected at A4 (E11, p95 12–36°). Contribution (i) is therefore a contract, not a
   deployable pointing controller.
5. **Learned policies were trained on K = 1 leaf only; scripted rows go to K = 6; K > 6 is untested** (H7). Leaves are discs, placed on a
   ray band; occlusion by real foliage, by the gripper's own payload, or by moving objects was not modelled (H11).
6. **The perception path is not bit-reproducible on this GPU.** Physics is bit-identical run to run; the render → student path is not
   (|Δc_hat| ≤ 0.26). Every single-run effect is therefore read against a measured floor — ±1 correct stop / 128 scenes on the 0.15 line
   (E23), 0 flips / 768 scene-pairs on vel15 (F7) — and effects below twice the floor are not claimed (H14).
7. **The student is a pilot-sized model.** Trained on 5,000 (sim-v1) and 5,100 (AP) frames; the main dataset was never generated and the
   final student never trained (H3, H4). The HIDDEN class is tested only through the output-contract leak test (A8), never end to end.
   The 0.98 precision bar on live moving frames is met only with the border margin and the FK mask (C2); the keypoint route's false claims
   are not fixed at the model (A16).
8. **The reach endpoint is a 3 cm sphere around the target with a 300-step dwell; no grasp tolerance was ever stated** (H8). The right arm's
   velocity limit was never varied (H5); U-stop under vel15 and the store rule were never built or confirmed (H9).
9. **Statistical power is what three seeds give.** Every registered comparison uses 384 scenes (3 × 128) and paired intervals; effects of a
   few percentage points sit inside the floors above and are reported as such (E24: +4 scenes, not supported). The plateau budget rule is
   blind to a later gain of up to 7.5 pp by construction (F10 record).
10. **Some numbers are handoff-only.** Rows marked HANDOFF-ONLY in the register (A2, A4, A17, C6, and the retractions in §G that name no root)
    cite a handoff whose artefacts were not preserved as a root; they are quoted with that provenance note or not at all.
11. **Two incidents touched the record and are disclosed:** the un-gated deletion of a live grid root (STEP79, ≈ 9 min GPU lost, nothing
    else) and a screen capture that recorded the operator's desktop (STEP103, deleted, never staged). Neither affects a registered number.
