# HANDOFF — Dual-arm v3 deployment session, 2026-07-16

For the next Claude session (or human) picking this up. Everything below was
built, broken, diagnosed, and fixed in one day; read the VERIFIED RIG FACTS
and BUGS sections before running anything.

## TL;DR

The dual-arm stack went from "zero deployment code" to: both arms enabled and
driven simultaneously under a 12-DOF OSCBF filter on real hardware (3000-step
live run, zero inter-arm collision frames), the v3 RL policy validated
closed-loop in PyBullet, one live policy attempt on hardware (ended in a
recoverable motor fault — root-caused and fixed), and a record-in-sim →
replay-on-hardware pipeline as the safer path forward. Three geometry bugs
were found that silently poisoned everything before they were fixed.

## VERIFIED RIG FACTS (physical ground truth, do not re-guess)

- **CAN mapping: can1 = LEFT/camera arm (+y), can0 = RIGHT/reach arm (−y).**
  Opposite of the repo's old can0=left guess. Verified via the dual mirror +
  physical inspection.
- **Base separation 0.32 m** center-to-center (training URDF used 0.30).
  Arms parallel, same facing; otherwise matches training layout.
- Frame convention: training URDF (`dual_piper.urdf:13,383`) puts LEFT at
  +y, RIGHT at −y. `dual_config.py`'s legacy OFFSET constants are the
  OPPOSITE sign — never use them for policy obs.
- Right arm has NO physical ZED; the camera bar in sim + the 5 ZED collision
  spheres per arm are a deliberate "fictive cam" (conservative, keep them).
- Firmware 1.6.post5 both arms.

## WHAT WAS BUILT (all in oscbf/dual_arm/ unless noted)

| File | Role |
|---|---|
| `dual_env.py` → `DualPiperRealEnv` | Two PiperRealEnvs behind one 12-DOF plug; works with robot_ops gated_enable/SafeSession. `make_dual_env("real")` no longer raises. |
| `dual_env.py` → `DualSimPiperEnv(mirror=True)` | display-only twin mode + `set_mirror_q(q12)` |
| `dual_policy_deploy.py` | live closed-loop v3 deploy: 51D obs builder, checkpoint loader, 12-DOF K_BRIDGE bridge, dual CBF, dry/hold/live ladder, 90% envelope startup check |
| `dual_policy_record_replay.py` | `record`: policy runs in PyBullet only, saves npz; `replay`: hardware tracks the recording (ease-to-start + P+FF tracking + CBF backstop), dry/hold/live. Opt-in smoothing flags (--accel-max/--ema/--stop-dist, default OFF per operator preference) |
| `mirror_dual_in_sim.py` | dual digital twin, read-only, 50 Hz (patterned on sim_to_real/mirror_real_in_sim.py) |
| `run_dual_filtered.py` | gained --backend real + dry/hold/live + --base-sep + no_filter-refusal on real |
| `dual_config.py` | gained `joint_limit_factor` param (deploy passes 0.9) |
| `robot_ops/__main__.py`, `robot_ops/runners.py` | BUGFIX: --can-port was silently dropped → every command connected to can0 regardless |

Also: `/mnt/data/WORKSPACE_GROUND_TRUTH.md` — full workspace audit (Q1–Q8,
policy contract, gap list) that seeded this session. Still accurate except
the gaps it lists as unbuilt are now built.

## THE THREE GEOMETRY BUGS (each silently poisoned earlier results)

1. **Base-offset sign swap**: obs builder initially used dual_config's
   OFFSET constants (left −0.15) — training uses left +0.15. Every
   world-frame obs term was 0.30 m off in y → policy output garbage
   (q_des beyond joint limits). Caught in --mode dry; fixed; verified by
   closed-loop PyBullet convergence (~4 cm).
2. **EE frame**: `Manipulator.ee_position()` adds a 20 cm gripper-TCP offset;
   training's `right_link6` obs term is the raw link origin. Fixed to use
   `joint_to_world_transforms(q)[-1]`.
3. **CAN mapping swap**: can0 was assumed left/camera; physically can1 is.
   Found via the dual mirror ("arms are swapped"). All dual_arm script
   defaults now can-left=can1, can-right=can0. **Any recording or run made
   before this fix has the arms crossed** — traj_v3.npz from 14:07 is
   invalid; re-record.

## HARDWARE EVENTS LOG

- Both arms enabled for the first time (can0 then can1 — second one initially
  hit the dropped --can-port bug and silently re-enabled arm 1; fixed).
- `run_dual_filtered --backend real --mode live`, 3000 steps @ qdot_max 0.25:
  min inter-arm clearance +0.061 m, 0 collision frames, filter active 57%,
  clean exit. (Caveat: ran pre-CAN-swap-fix, so clearance bookkeeping was
  computed with arms crossed — physically fine, numbers indicative only.)
- v3 policy live attempt (20 s, qdot_max 0.15): tracked the sim equilibrium
  but the policy pins wrists AT hard limits; right j6 ground against its stop
  → motor driver error [5], right arm self-disabled ~14 s. Left ended at
  j5/j6 hard limits. **Fix since: joint_limit_factor=0.9** (training's soft
  limits) + startup refusal if any joint starts outside the envelope.
- Recovery lore: motor error + TEACH_MODE after manual handling → physical
  mode button, then `clear_joint_errors()`, then robot_ops enable.
- Homing stall (new instance): left j6 stalled 2.05 rad short from a low pose
  (ZED-sphere sweep vs table barrier in the relaxed homing filter). Retry
  from a raised pose works; known j4 stall (~0.46 rad) also still open.
- Replay attempt: timed out in ease-to-start because the recording began at
  the folded all-zeros pose which is OUTSIDE the 90% envelope (j2/j3
  envelope excludes 0). Fix since: replay skips to the first in-envelope
  pose; ease timeout now scales with distance.

## VALIDATION STATE OF THE V3 POLICY PIPELINE

- Offline: obs shapes/order verified against training cfg; checkpoint
  (51→12, no obs normalization — `empirical_normalization: false`, raw obs)
  loads and runs; closed-loop PyBullet converges to ~4–5.5 cm from the target
  from BOTH the training default pose and arbitrary real poses, at 0.30 m and
  0.32 m separation, with and without the 0.9 envelope.
- NOT yet verified: bit-exact obs equivalence vs Isaac (no golden-pairs dump
  exists for the dual env — building one is the rigorous next step), and no
  successful live policy run post-fixes yet.
- The policy commands large saturating position targets by nature (trained
  under PD + 1.5 rad/s sim velocity limit); |qdot_des| >> qdot_max is normal,
  direction is what matters.

## IMMEDIATE NEXT STEPS (in order)

1. Home both arms (`--can-port can1` AND `can0`) so they're in-envelope.
2. `python -m oscbf.dual_arm.mirror_dual_in_sim` — confirm twin matches.
3. Re-record: `record --target-pos 0.325 -0.175 0.35 --duration 10
   --from-real --out traj_v3.npz` (mapping now correct), review in GUI.
4. Replay ladder: `replay traj_v3.npz --mode dry` → `--mode live`.
5. If replay is clean, optionally retry the live closed-loop policy
   (`dual_policy_deploy --mode dry/hold/live`) — now with correct mapping,
   correct frames, and the 0.9 envelope.

## BACKLOG (unchanged priorities from the audit + this session)

- Live camera → TargetEstimator integration (the `TargetSource` seam in
  dual_policy_deploy.py is ready; perception/estimator.py is built; ROS/ZED
  availability on this workstation unconfirmed — historically Jetson-only).
- Golden-pairs obs bit-verification for the dual env.
- Homing stalls (j4 0.46 rad, j6 from low poses) root cause.
- piper_control version bump (installed 1.5.0 is 8 commits behind checked-out
  HEAD incl. joint-limit fixes).
- `_streamed_enable_recovery` still untested on hardware.
- jax is CPU-only in the oscbf env (CUDA jaxlib not installed) — CBF solve
  times are fine (~ms), not blocking.

## PROVENANCE NOTE (unexplained, keep an eye on it)

`oscbf/robot_ops/dual_preflight.py` + `README_OPERATIONS.md` §7 were written
2026-07-16 ~11:00 by a background process this session did NOT dispatch (a
task notification claimed work never requested; a later notification appeared
to echo private user input and was treated as untrusted). The files were
audited read-only: dual_preflight.py is genuinely read-only/benign and was
even used successfully. But the origin was never explained. If more
unrequested files appear, audit before use.

## OPERATOR PREFERENCES ESTABLISHED THIS SESSION

- Record/replay default = RAW policy motion; smoothing (--accel-max, --ema,
  --stop-dist) is opt-in only.
- The fictive right-arm camera (visual + collision spheres) is intentional.
- Reality ladder (dry → hold → live) with explicit confirmation gates before
  enable AND before motion is the required pattern for anything new.
