# CC Task: Read-only exploration of the Piper hardware control stack

## Context
Read `HANDOFF_real_robot_control.md` (in the repo root, or ask for its path) FIRST.
It describes the intended architecture. Your job is to verify what is ACTUALLY on
disk and produce a complete inventory so a hardware session can start with zero blind spots.

## Scope (READ-ONLY — hard rules)
- Explore ONLY:
  1. `/mnt/data/oscbf-piper-fork/oscbf/sim_to_real/` — every file
  2. `/mnt/data/piper_control/` — focus on `src/piper_control/` but list the whole tree
- Do NOT edit, move, or create files inside these folders.
- Do NOT run ANY script from these folders. Several touch the real arm over CAN
  (enable/reset can make the arm SAG or MOVE). No `python -m`, no imports that
  execute connection code. Static reading only (`cat`, `grep`, `ls`, `wc`).

## Tasks
1. **Tree + sizes.** Full file listing of both folders (name, size, last modified).
2. **File-by-file inventory** for `sim_to_real/`: for each `.py`, one short block —
   purpose, key classes/functions with signatures, CLI args if any, whether it can
   command motion (MOTION / READ-ONLY / SIM-ONLY), and which handoff section it
   maps to (§2–§9) or "UNDOCUMENTED" if the handoff never mentions it.
3. **piper_control inventory**: same treatment for `piper_init.py`,
   `piper_interface.py`, `piper_connect.py`, and anything else in `src/piper_control/`.
   Confirm `reset_arm()` matches the handoff's description (disable→enable loop,
   no home command). Note the exact enums/constants used
   (`ArmController.POSITION_VELOCITY`, `MoveMode.JOINT`, MIT variants,
   `set_collision_protection`).
4. **Staleness cross-checks** (the handoff's known failure mode #1):
   ```bash
   grep -c "_q_setpoint" /mnt/data/oscbf-piper-fork/oscbf/sim_to_real/piper_real_env.py   # expect 11
   grep -n "self.u_min" /mnt/data/oscbf-piper-fork/oscbf/sim_to_real/run_filtered_random_self_ext_col_v3.py
   grep -n "h_self\|h_base\|link_self_collision_data" /mnt/data/oscbf-piper-fork/oscbf/sim_to_real/run_filtered_random_self_ext_col_v3.py
   ```
   Also verify: the gated-reset prompt (`is_ready()` check before `input()` before
   `enable()`) exists in `run_filtered_smooth.py` AND the v3 runner; HOME_POSE is
   `[0, 0.5, -0.5, 0, 0.1, 0]`; setpoint leash = 0.05 rad; homing max_steps = 2400.
   Report PASS/FAIL for each with line numbers.
5. **Handoff-vs-disk diff.** List every claim in the handoff you could NOT confirm,
   and every significant thing on disk the handoff doesn't cover (extra runners,
   logs, npz files, configs, URDFs, dead code).
6. **Dual-arm stub status.** Locate `make_dual_env` / `DualPiperRealEnv` stub,
   quote the current stub body, note what interface it's expected to satisfy.

## Output
Write ONE file: `EXPLORATION_hw_stack.md` in the repo root
(`/mnt/data/oscbf-piper-fork/`). Structure: 1. Trees, 2. sim_to_real inventory,
3. piper_control inventory, 4. Staleness checks (PASS/FAIL table),
5. Discrepancies & undocumented files, 6. Dual-arm stub status.
Terse, factual, line-number references. No recommendations — inventory only.

## Definition of done
- `EXPLORATION_hw_stack.md` exists and covers all 6 sections.
- Zero files modified in the two explored folders (confirm at the end with `git status` in the fork).
- No hardware-touching code executed.
