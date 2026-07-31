# CC Task: Build `robot_ops` — the single, safe, structured entry point for the real Piper

## Required reading FIRST (in this order)
1. `HANDOFF_real_robot_control.md` (in `~/Downloads/`, copy it into the fork root first)
2. `EXPLORATION_hw_stack.md` (fork root)
3. `oscbf/sim_to_real/piper_real_env.py` and `run_filtered_smooth.py` (the two verified-current files)

## Problem
`sim_to_real/` grew by copy-paste. Result: 10+ runners where safety-critical code
(gated reset, homing config, HOME pose) is duplicated and has silently diverged —
most runners still have an UNGATED `env.enable()` (arm sags without warning) and a
stale HOME pose. The fix is structural: ONE new package where safety code exists in
exactly ONE place and every entry point uses it.

## Hard rules
- **Do NOT modify anything in `/mnt/data/piper_control/`** — it is an upstream git
  checkout (v1.5.0). Wrap it, never fork it.
- **Do NOT modify or delete anything in `oscbf/sim_to_real/`** — it stays as the
  archive. The new package imports `PiperRealEnv` from it (it is verified current;
  do NOT rewrite the setpoint bridge).
- **Do NOT run anything that touches CAN/hardware.** All testing via `--backend sim`
  (PyBullet) only. Hardware validation is a human checklist you write, not a step you run.
- Python 3.11, same conda env (`oscbf`). No new heavy dependencies.

## Build: `oscbf/robot_ops/` package

### Core modules (safety code lives here and ONLY here)
1. **`preflight.py`** — `run_preflight(can_port) -> PreflightReport`:
   CAN interface exists and is UP (parse `ip -details link show can0`, no sudo needed
   for reading); SDK connects; joint positions readable N times with timing;
   `get_motor_errors()` clean; `format_status()` captured; firmware version read.
   Any failure → clear human-readable diagnosis + suggested fix. Never enables.
2. **`safety.py`** —
   - `gated_enable(env, auto_yes=False)`: THE ONLY PLACE `env.enable()` may be called
     from. Logic: if `env.is_ready()` → enable (no-drop path, say so). Else: loud
     multi-line warning ("arm WILL power-cycle and SAG — support it / compact pose"),
     show current q, require the operator to type `yes` (not just Enter). `auto_yes`
     exists for scripted use but prints an unmissable banner and 3 s countdown.
   - `SafeSession` context manager: wraps env; `__exit__` ALWAYS calls `env.hold()`
     on any exception (incl. KeyboardInterrupt), logs motor errors + arm status
     (flag `ArmStatus.COLLISION`) before returning, never re-raises past cleanup.
   - `check_health(env)`: motor errors / collision status / control-mode-dropped-out
     probe, callable periodically from loops (every ~200 steps).
3. **`homing.py`** — single source of truth. `HOME_POSE_OPEN = [0, 0.5, -0.5, 0, 0.1, 0]`;
   the relaxed `_HomingConfig` (limits + table only) and `go_home(env, cbf_home,
   max_steps=2400, tol=0.03, kp=0.8)` ported verbatim in behavior from
   `run_filtered_smooth.py` (:322–:352 region), re-anchoring the setpoint before/after.
4. **`config.py`** — dataclasses for the standard barrier set (EE box, table spheres,
   self-collision pairs, base keep-out, alphas), defaults matching
   `run_filtered_smooth.py`. One place to change the box.

### Operator entry points — ONE CLI: `python -m oscbf.robot_ops <cmd>`
| cmd | does |
|---|---|
| `connect` | wraps `piper_connect.find_ports()/activate()` (this is the sudo `ip link` step); prints which ports found/activated; idempotent |
| `status` | preflight report; NO enable; exit code 0/1 (usable in scripts) |
| `mirror` | read-only digital twin (reuse `mirror_real_in_sim` logic) |
| `enable` | preflight → `gated_enable` → hold → exit (leaves arm ready) |
| `home` | preflight → gated_enable → `go_home` → hold |
| `off` | drive near a compact rest pose via the filter, then prompt, then `power_off()` — the ONLY sanctioned depower path |
| `run smooth [--brain waypoint|ou] [...]` | the validated demo: refactor of `run_filtered_smooth.py` importing gate/homing/config from the core modules (no copy-paste); identical flags & behavior; `--backend sim|real`, sim default |
| `run random [...]` | the v3 demo REBUILT on the shared core (OU brain, full barrier set, `alpha=4h`, task/identity objective) — this supersedes the stale v3 for real use |

Every `run` subcommand: `--backend sim` default; real path always preflight →
gated_enable → optional `--home-first` → SafeSession loop (with periodic
`check_health`) → hold. Ctrl-C anywhere = hold, clean exit, log saved if `--log`.

### Structure & quality
- Type hints, docstrings stating MOTION / READ-ONLY at the top of every module.
- No `sys.path` hacks; proper relative imports; `__main__.py` with argparse subcommands.
- Logging via `logging` (INFO default, `--verbose`), not bare prints, EXCEPT the
  safety gate warnings which stay as loud raw prints.
- Constants (leash, dt, qdot caps) imported/echoed from their source of truth, not re-typed.

## Deliverable 2: `oscbf/robot_ops/README_OPERATIONS.md`
Written for a fresh terminal, zero context. Must contain:
1. One-time setup (conda activate line, cd line).
2. The exact session order with copy-paste commands:
   `connect` → `status` → (`mirror`) → `enable` or straight to `run` → `off`.
3. A table: every command, what it does, motion or not, gated or not.
4. The kill-switch ritual (second terminal, `sudo ip link set can0 down` pre-typed,
   e-stop in hand) and the 4 non-negotiables from the handoff §"Session ritual".
5. Troubleshooting: the failure modes from handoff §9 mapped to which command fixes them.

## Testing (sim only — you cannot touch hardware)
- `run smooth --backend sim --steps 300` and `run random --backend sim --steps 300`
  complete without exceptions, respect the barrier set, and produce a `--log` npz
  that `plot_filter_actions.py` can open.
- `status` against no-hardware fails GRACEFULLY with a clear message (no traceback).
- Unit-test `safety.gated_enable` with a mock env: ready→no prompt; not-ready→requires
  literal `yes`; anything else aborts without calling enable.
- Static check: `grep -rn "\.enable(" oscbf/robot_ops/` must show enable called
  ONLY inside `safety.py`. Include this grep in the final report.

## Deliverable 3: hardware validation checklist (end of README)
Ordered human checklist for Taher's first real session with the new package
(status → mirror → enable from compact pose → home → run smooth 500 steps
qdot_max 0.15 → off), with expected observation at each step.

## Definition of done
1. Package builds & both sim runs pass; unit tests pass.
2. `grep` proves single-point enable.
3. README_OPERATIONS.md complete per spec.
4. `git status`: NOTHING changed in `sim_to_real/` or `/mnt/data/piper_control/`;
   all new files under `oscbf/robot_ops/`.
5. Short final report: file list, test output, the enable-grep, any deviations.
