# Piper robot_ops — Operations Manual

For a fresh terminal, zero context. Everything real-robot goes through
`python -m oscbf.robot_ops <cmd>`. Safety-critical code (the gated enable, the
homing filter, hold-on-exit) lives in exactly one place — never copy it into
new scripts; import it.

---

## 1. One-time setup (each new terminal)

```bash
source /mnt/data/miniconda3/etc/profile.d/conda.sh
conda activate oscbf
cd /mnt/data/oscbf-piper-fork
```

## 2. The session, in order (copy-paste)

```bash
# 0. SECOND terminal, kill switch pre-typed and left sitting there:
sudo ip link set can0 down        # <- do NOT press Enter; keep it ready

# 1. Bring the CAN bus up (sudo password prompt; idempotent, once per power-cycle)
python -m oscbf.robot_ops connect

# 2. Is the arm connected and healthy? (read-only, exit code 0 = ready)
python -m oscbf.robot_ops status

# 3. (optional) live digital twin — URDF-vs-reality check, read-only
python -m oscbf.robot_ops mirror

# 4. Enable the arm (gated: asks you to type 'yes' before any drop-causing reset)
python -m oscbf.robot_ops enable

# 5. (optional) filtered move to the open HOME pose
python -m oscbf.robot_ops home

# 6. A demo — ALWAYS rehearse in sim first, then real, short and slow:
python -m oscbf.robot_ops run smooth --backend sim
python -m oscbf.robot_ops run smooth --backend real --steps 500 --qdot_max 0.15 --home-first --log run.npz
python -m oscbf.robot_ops run random --backend sim
python -m oscbf.robot_ops run random --backend real --steps 300 --qdot_max 0.15

# 7. End of session: park compact + explicit power-off (the ONLY depower path)
python -m oscbf.robot_ops off
```

Plots afterwards (same log format as before):

```bash
python oscbf/sim_to_real/plot_filter_actions.py run.npz --view velocity --save actions.png
python oscbf/sim_to_real/plot_filter_actions.py run.npz --view position --save tracking.png --dt 0.005
```

## 3. Command reference

| Command | What it does | Motion? | Gated? |
|---|---|---|---|
| `connect` | find + activate CAN adapters (`sudo ip link ...`); idempotent | no | — |
| `status` | preflight health report; exit 0/1 for scripts | no (read-only) | — |
| `mirror` | PyBullet digital twin of the real arm | no (read-only) | — |
| `enable` | reset+enable if needed, leave arm holding | RESET RISK (sag) | yes — type `yes` |
| `home` | enable, then filtered move to open HOME `[0, .5, -.5, 0, .1, 0]` | YES | yes + Enter before motion |
| `off` | filtered park at compact rest, then power off | YES + DEPOWER | yes, twice (`yes` to enable if needed, `yes` to depower) |
| `run smooth` | min-jerk waypoints (or `--brain ou`) + accel limit, full barriers, α=10h | sim: no / real: YES | yes + Enter before motion |
| `run random` | OU random walk, full barriers, α=4h, `--objective task\|identity` | sim: no / real: YES | yes + Enter before motion |

Real `run` path is always: preflight → gated enable → optional `--home-first`
→ SafeSession loop (health probe every 200 steps) → hold. **Ctrl-C anywhere =
the arm HOLDS position** (stays powered); it never drops on exit. `--yes`
skips the typed confirmation for scripted use (loud banner + 3 s countdown).

Shared flags on hardware commands: `--can-port` (default can0), `--dt`,
`--qdot_max` (this is both the env clamp AND the QP bound — the filter
certifies exactly what executes). The setpoint leash (0.05 rad) comes from
`PiperRealEnv.setpoint_leash` — the one source of truth.

## 4. The non-negotiables (every real run)

1. **E-stop physically in hand** — not "nearby".
2. **Kill switch ready** in the second terminal: `sudo ip link set can0 down`
   pre-typed, cursor on it.
3. **Workspace completely clear** — the random brain explores the whole
   envelope and the ELBOW swings outside the EE box.
4. **Compact, supported pose before any enable** — a reset briefly depowers
   the arm and it SAGS. The gate will ask; take it seriously.

Also: end sessions with `off` (park + explicit depower), not by walking away —
after a process exits, the firmware watchdog may disable the arm and it sags
from wherever it was left.

## 5. Troubleshooting (handoff failure modes → what fixes them here)

| Symptom | Cause (handoff) | Fix |
|---|---|---|
| `status` says interface missing/DOWN | CAN not up (once per power-cycle) | `connect` (or the kill-switch was used — `connect` again) |
| `TimeoutError: reset_arm` during enable | first enable rounds can fail (teach-mode exit, slow firmware) | run `enable` again; if repeated, check `status --verbose` for teach mode / errors, check e-stop not engaged, power supply solid |
| `TimeoutError: reset_arm` REPEATEDLY, status clean (NORMAL, teach OFF, no errors) but `ctrl_mode` stuck at STANDBY | firmware 1.6.post5: motors enable but a SINGLE-SHOT CAN mode-switch (0x151) is ignored — seen 2026-07-07 | `enable` now auto-falls-back to the **streamed enable** (AgileX-canonical: mode switch + enable + hold-at-measured streamed at 50 Hz for 6 s — watch for `[safety] trying STREAMED enable`). If that also fails: **press the physical mode button on the arm's base** (the confirmed manual fix), then rerun `enable`. Diagnostics: `python diag_mode_switch.py` (fork root, motion-safe). CAN-only attempts that did NOT fix it: `MasterSlaveConfig(0xFC,0,0,0)` + power-cycle |
| Arm "enabled" but limp, 0 A current | raw piper_sdk init bug | never bypass this package / piper_control; `enable` uses the proven `reset_arm()` path |
| Arm jumps on re-enable after hand-moving it | firmware snaps to last COMMANDED setpoint | never hand-position and expect it to stay; use `home` (filtered) to move it |
| Arm sags unexpectedly at script start | unprompted reset (legacy v3 runners have this bug) | only use `robot_ops` entry points — the reset is structurally gated in `safety.gated_enable` |
| Fake 0.000 tracking error in plots | stale env without setpoint bridge | `grep -c "_q_setpoint" oscbf/sim_to_real/piper_real_env.py` must print 11 |
| Homing stalls short of HOME | full filter blocks benign poses | `home` already uses the relaxed (limits+table) filter; main loops keep the full filter |
| Joints drift ~0.3 rad right after enable | arm still settling when baseline q read | wait a beat after `enable` before `run`; `home` first is the robust pattern |
| Motion commands ignored, mode dropped | watchdog / mode dropout | the in-loop health probe reports it and the loop stops+holds; run `enable` again |
| Anything scary | — | e-stop, or Enter on the pre-typed `sudo ip link set can0 down` |

## 6. Hardware validation checklist (first real session with robot_ops)

Do these in order; each step states what you should observe. Abort at any
mismatch.

- [ ] **1. `connect`** → prints the found port (e.g. `('can0', '3-4...')`) and
  `active ports: ['can0']`, no traceback.
- [ ] **2. `status`** → `Preflight for can0: OK`; joint reads ~0.001–0.01 ms;
  q matches the pose you see; motor errors NONE; exit code 0.
- [ ] **3. `mirror`** → PyBullet window shows the arm's true pose. Gently push
  a joint (if limp) or just compare visually — twin matches reality. Ctrl-C.
- [ ] **4. `enable`** (arm compact + supported, e-stop in hand) → the gate
  prints the warning and current q; type `yes`; brief sag during reset, then
  `arm ENABLED and in CAN command mode`, collision protection 3, arm HOLDS.
- [ ] **5. `home`** → prompt, then a slow smooth ease to the open pose
  `[0, 0.5, -0.5, 0, 0.1, 0]` in ≤12 s; prints `reached home (max err ...)`.
- [ ] **6. `run smooth --backend real --steps 500 --qdot_max 0.15 --log first.npz`**
  → prompt, then visibly smooth purposeful motion; no barrier scares; Ctrl-C
  mid-run once ON PURPOSE → arm freezes and holds, clean exit. Re-run to
  confirm the no-reset path ("enabling is a no-op").
- [ ] **7. Plots**: `plot_filter_actions.py first.npz --view position --dt 0.005`
  → tracking error milliradians, not zero and not huge.
- [ ] **8. `off`** → arm parks at the compact rest pose, second `yes`, arm
  relaxes onto the bench from low height. Session over; kill CAN if done.

## 7. Dual-arm (Phase A — connectivity + topology, IN PROGRESS)

Status: **read-only connectivity tooling exists (`dual_preflight.py`); real
motion (`DualPiperRealEnv`) is not built yet.** `make_dual_env(backend="real")`
in `oscbf/dual_arm/dual_env.py` still raises `NotImplementedError` — that is
the sim-only dual-arm package, not this one. Everything under this heading
lives in `oscbf/robot_ops/` per the same one-safe-place rule as the
single-arm stack.

### 7.1 Gotcha: `conda activate oscbf` does not always win the PATH race

If another repo's venv (e.g. `isaac_so_arm101/.venv/bin`) is ahead of
miniconda on `PATH`, `conda activate oscbf` sets `$CONDA_DEFAULT_ENV` but
`python3` can still resolve to the other venv (wrong python, missing `jax`/
`oscbf`/`piper_control`). Verify with `which python3` after activating; if
it's not under `miniconda3/envs/oscbf/bin`, either fix `PATH` order or call
the interpreter explicitly:
```bash
/mnt/data/miniconda3/envs/oscbf/bin/python3 -m oscbf.robot_ops.dual_preflight
```
(Same footgun independently hit and documented in
`CLAUDE_CODE_TERMINAL_2026-07-09.md` for the ROS/python3.10 case — this is
the conda equivalent.)

### 7.2 Plug-in + connectivity sequence (copy-paste, READ-ONLY throughout)

```bash
# 1. Physically: both USB-CAN adapters plugged in, both arms powered on.

# 2. What interfaces does the OS see? (no sudo, no side effects)
ip -br link show type can

# 3. Bring both buses up (idempotent; same command as single-arm — it
#    activates every CAN interface it finds, not just one)
python -m oscbf.robot_ops connect

# 4. Passive dual-arm preflight: enumerates every interface, reads joints
#    10x on each, prints motor errors / enable state / control mode.
#    NO enable(), NO reset, NO motion — grep-verified, see dual_preflight.py
#    module docstring.
python -m oscbf.robot_ops.dual_preflight

# 5. Optional, per interface, once step 4 looks sane: watch raw CAN traffic
candump can0 -n 20
candump can1 -n 20        # if a second interface was found
```

Expected `dual_preflight` output shape (real example TBD — paste actual
output here once run against hardware):
```
--- can0  (usb_addr=<bus-port-id>) ---
Preflight for can0: OK
  CAN interface : exists=True up=True bitrate=1000000
  SDK connected : True
  joint reads   : OK (X.XXXX ms/read)  q=[...]
  motor errors  : NONE
  arm enabled   : False  control_mode=STANDBY

--- can1  (usb_addr=<bus-port-id>) ---
...
```

### 7.3 Topology decision — PENDING hardware run

**Not yet determined.** Fill this in from the pasted `dual_preflight.py`
output (the `usb_addr` values are the stable key — `iface` names like
`can0`/`can1` are assigned by udev/enumeration order and CAN swap across
reboots or replug order; usb_addr is tied to the physical USB port):

| Role | iface (as of last run) | usb_addr (STABLE — use this) | Notes |
|---|---|---|---|
| left (camera arm) | TBD | TBD | joint1 default -1.0 rad in training cfg |
| right (task arm) | TBD | TBD | reaches for the estimated target |

Open question from the task brief, to resolve from step 4's output before
Phase B: **one CAN bus with two node IDs vs. two separate USB-CAN adapters
(can0+can1)**. If `find_ports()` returns two distinct `(iface, usb_addr)`
pairs, it's the two-adapter topology and each arm gets its own
`PiperRealEnv`-equivalent instance keyed by `usb_addr`, matching the
`DualPiperFullConfig` 12-DOF split (`z = [q_left, q_right]`,
`oscbf/dual_arm/dual_config.py:3`).

**Gate: do not proceed to building `DualPiperRealEnv` (Phase B) until this
table is filled in from a real `dual_preflight.py` run and the operator has
explicitly said to continue.**
