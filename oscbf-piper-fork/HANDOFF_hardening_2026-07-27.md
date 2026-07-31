# HANDOFF — dual-arm stack, session 2026-07-27

Successor to `HANDOFF_dual_arm_v3_deploy_2026-07-16.md` and
`CALIBRATION_REPORT_j6.md` (2026-07-23). Read those first for the geometry and
j6 history; this covers what changed today and what is open.

**Headline: the first successful live post-fix replay happened this session.**
The dual-arm v3 record→replay path now works end to end on hardware.

---

## 1. State at a glance

| Area | State |
|---|---|
| CAN L/R assignment | **SOLVED** — resolved from adapter USB serial, no longer a per-session ritual |
| Right j6 frame | **RESOLVED** — re-zeroed 2026-07-23, confirmed empirically by today's live run |
| Live replay | **WORKS** — `traj_v3.npz` replayed cleanly on hardware 2026-07-27 |
| Telemetry seeding | **FIXED** — settled reads with validation |
| Deflection metric | **FIXED** — split into saturation vs barrier work, with attribution |
| Abort protection | **ADDED** — tracking gate (replay) + stall gate (deploy) |
| Closed-loop deploy | **NEVER RUN post-fix** — still the untested path |
| Oscillation / speed | **OPEN** — see §6 |

---

## 2. The live replay that worked (2026-07-27)

```
track_err  0.049 → 0.021 → 0.035 → 0.041 → 0.048 rad   (flat, final 0.047)
max CBF deflection 0.245 rad/s
no motor faults; both arms held at the end
```

Against the 2026-07-23 failure: `track_err` ran away 0.049 → **1.049**, deflection
**3.151**, right arm tripped motor error `[5]` and self-disabled.

Two things this establishes:
- **The j6 firmware zero held.** The right arm tracked j6 out to +1.168 rad — the
  same class of command that drove the 180°-flipped bracket into steel on 07-23.
  This answers the PSU-persistence question empirically.
- **The `--mode sim` preview is predictive.** Preview said worst track_err 0.050 /
  defl 0.214; live measured 0.048 / 0.245. Use it as a gate before every live run.

---

## 3. What was built

### 3a. CAN port resolution by adapter serial (`oscbf/dual_arm/can_ports.py`, NEW)
`canN` names come from USB enumeration order and were seen swapped on 07-21 and
07-23. Now resolved from each candleLight adapter's unique USB serial.

| Role | Serial | USB socket |
|---|---|---|
| LEFT / camera | `003E00365746570F20383839` | `-5.1.1` |
| RIGHT / reach | `001D00375746571620383839` | `-4.1.1` |

- **Stop passing `--can-left` / `--can-right`.** Every dual script resolves and
  prints `[can_ports] resolved by adapter serial: ...`. Raises rather than guessing.
- `tools/70-piper-can.rules` (udev) renames interfaces to `can_left`/`can_right`
  system-wide. **NOT YET INSTALLED** (needs sudo) — see §6.
- `tools/piper-can-aliases.sh` — `canup` / `canoff` / `canwho`, name-independent.
  **`canoff` drops BOTH arms**; the old `ip link set can0 down` kills only one.
- ⚠️ This pins the **ADAPTER, not the ARM**. Swapping CAN cables between adapters
  inverts the mapping silently. Label them. Mirror check is required **after any
  re-cabling** (no longer every session).

### 3b. `replay --mode sim` preview
Runs the exact replay loop (same CBF, same K_TRACK bridge, same ease-to-start,
same envelope skip) against PyBullet. `--from-real` seeds it from the real poses.
**CAVEAT: kinematic only.** It cannot see firmware encoder zeros — a recording
made before a re-zero previews perfectly and still faults the arm.

### 3c. Part A verification → `VERIFICATION_findings.md`
Three claims investigated read-only. Full detail there; the consequences:

- **A1 — `--from-real` was racing telemetry, not using defaults.**
  `get_joint_positions()` is a *cached* accessor (`piper_control/piper_interface.py:532`
  returns the SDK's last message struct). The `for _ in range(10)` "warm-up" idiom
  has no sleep and no validation, so it settles nothing. Bad seeds started the sim
  outside the joint envelope — the real cause of the "skipping 118 steps" line.
- **A2 — the `explicit override` log line was lying.** Resolution ran twice; the
  second pass misread the first pass's own output as operator intent.
- **A3 — the CBF was NOT limiting the approach, and the premise was wrong too.**
  `corr(dist, defl) = +0.940` (deflection *falls* on approach). The ~0.086 m
  endpoint was a `--duration 10` truncation artifact; the un-homed policy actually
  converges to ~0.055 m at t≈15 s. **Biggest finding: aggregate "deflection" is
  97–98% benign `qdot_max` saturation during record, and is not comparable between
  record and replay.**

### 3d. Part B hardening

| Item | What landed |
|---|---|
| **B1** | `oscbf/robot_ops/telemetry.py` (NEW) — `read_joint_positions_settled()`: n consecutive plausible+stable reads. Wired into `_read_real_poses`, `preflight`, `DualPiperRealEnv.__init__`. `zero_j6` delegates to a shared primitive, behaviour unchanged. |
| **B2** | Homing budget 2400 → 3600 steps, plus an explicit `STILL CONVERGING` vs `BLOCKED` diagnosis line. |
| **B3** | `oscbf/dual_arm/abort_gate.py` (NEW) — `TrackingAbortGate` (replay, 0.15 rad sustained 0.5 s) and `StallAbortGate` (deploy). CLI-tunable. |
| **B4** | `oscbf/dual_arm/filter_diag.py` (NEW) — splits `sat` vs `barrier_defl`, attributes the limiting barrier group, end-of-run summary. Wired into all four runners. |
| **B5** | LEFT j6 soft-clamped to **+1.30** (resistance measured at +1.401, likely ZED cable). Keyed by **adapter serial** in `robot_ops/config.py`, applied in 3 consumers: setpoint clip, CBF barrier, `jog` refusal. RIGHT deliberately unclamped. Applied in sim too. |
| **B6** | alpha 15 → 4 was implemented, verified in the random-brain regime, then **REVERTED to 15** at operator request. Now a `--alpha-gain` flag. See §6. |
| **B7** | A2 message fix; `DUAL_ARM_CHEATSHEET.md` rewritten. |

### 3e. Deviations from the task spec, and why

1. **B1's partial-frame rule.** The spec's "reject if ≥4 joints are exactly 0.0"
   does NOT catch the partial frame actually observed —
   `[-0.1195, 0.0269, -0.1005, 0., 0., 0.]` has only three zeros. The Piper sends
   j1–j3 and j4–j6 in **separate CAN frames**, so detection is per frame GROUP.
   A lone exact zero is normal on this rig (j4 reads 0.0 in valid frames).
2. **B3 could not apply to deploy as written.** Deploy has no reference
   trajectory; its `q_des` is an attractor, and `|q_des − q|` measures **4.93 rad**
   normally (K_BRIDGE=5.0). A 0.15 rad gate would abort every run on step one.
   Implemented `StallAbortGate` (commanded but not moving) instead.
3. **B4 attribution method.** Duals are unreachable (`safety_filter` discards
   them). An exact active set is ALSO unreachable: cbfpy is **interior-point**, so
   binding rows converge to ~5e-3 from zero, never to it — the first
   implementation reported 0% for every group while `barrier_defl` was plainly
   nonzero. Uses the spec's sanctioned **min-margin** method. Read the percentages
   as "was the binding constraint", not "was violated".
4. **No EE-box group exists** in `DualPiperFullConfig` (its docstring drops it for
   the dual case). There IS a base keep-out group the spec omits.

---

## 4. Files

**New:** `oscbf/robot_ops/telemetry.py`, `oscbf/dual_arm/can_ports.py`,
`oscbf/dual_arm/filter_diag.py`, `oscbf/dual_arm/abort_gate.py`,
`tools/70-piper-can.rules`, `tools/piper-can-aliases.sh`,
`tests/test_telemetry.py`, `tests/test_joint_limit_override.py`,
`VERIFICATION_findings.md`, `CALIBRATION_REPORT_j6.md` (copied in from Downloads).

**Modified:** `dual_policy_record_replay.py`, `dual_policy_deploy.py`,
`run_dual_filtered.py`, `dual_env.py`, `dual_config.py`, `dual_enable.py`,
`dual_off.py`, `dual_home.py`, `j6_offset_probe.py`, `mirror_dual_in_sim.py`,
`robot_ops/{config,preflight,homing,zero_j6,__main__}.py`,
`DUAL_ARM_COMMANDS.md`, `DUAL_ARM_CHEATSHEET.md`.

**Tests:** 17 passing. Run with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -q`
(ROS2's `launch_testing` plugin autoloads from `/opt/ros/humble` and crashes on a
missing `lark`). `pytest` was installed into the `oscbf` conda env this session.

**Trajectories:**

| File | Recorded | Final dist | Status |
|---|---|---|---|
| `traj_v3.npz` | 10:18:19 | 0.0863 m | **Live-verified on hardware.** Un-homed start (skips 118 steps). Keep as fallback. |
| `traj_v4.npz` | 11:15:45 | 0.0310 m | Homed start, min approach 0.0179 m. **Never replayed on hardware.** ⚠️ Recorded while `alpha_gain=4`; the default is now 15 — re-record for consistency. |

---

## 5. Reading the new log lines

```
[can_ports] resolved by adapter serial: LEFT=can1, RIGHT=can0   <- arm assignment confirmation
[config] soft joint-limit override LEFT: j6 -> [-2.0944, +1.3000] rad
  [  6.0s] track_err=0.023  sat=0.190  barrier=0.011  [control_limit]
```

| Field | Healthy | Meaning |
|---|---|---|
| `track_err` | ≤ 0.05 rad flat | gate fires at 0.15 sustained 0.5 s |
| `sat` | large, steady | benign `qdot_max` clamping — **ignore it** |
| `barrier` | ~0.02–0.09 | real safety work |
| `[...]` | `control_limit` | which group is binding; a collision group appearing is notable |

---

## 6. OPEN — candidates for next session

**Control behaviour (operator-raised, unresolved):**
1. **Oscillation / limit cycle.** The policy converges to 0.0179 m at t≈9 s then
   wanders back out to 0.0546 m by t=15 s. This is the v3 policy's bang-bang
   behaviour (saturating target every tick), not a filter artifact. Opt-in knobs
   exist and are all defaulted OFF: `--stop-dist` (ends the recording at
   convergence — most direct fix), `--ema` (damps the target), `--accel-max`.
   None have been tried on hardware.
2. **Motion is slow.** Entirely `--qdot-max 0.15`; `sat` of 11–24 rad/s shows the
   policy wants ~100× more, and `control_limit` binds 100% of steps. Raising it is
   a judgement call now that a live replay has succeeded. Note replay caps at
   `min(flag, recording's value)` — so recording faster still allows replaying slower.

**Deferred / unvalidated:**
3. **udev rule not installed** (needs sudo + a replug). Until then interfaces stay
   `can0`/`can1`; the code layer works regardless.
4. **`alpha_gain=4` is unvalidated for this workload.** It measured better in the
   random-brain *collision* regime (max `barrier_defl` halved 1.27→0.62, clearance
   slightly better, 0 collisions) but the v3 policy runs **joint-limit-bound ~79%
   of steps**, which that test never exercised. Default is 15; A/B it with
   `--alpha-gain 4` if the limit-cycle work makes it relevant.
5. **Closed-loop `dual_policy_deploy --mode live` has never been run post-fix.**
   The record→replay path is the validated one. `StallAbortGate` is wired but has
   only been reasoned about, not exercised on hardware.
6. **`joint_limit` binds 79.2% of steps** from the homed start (was ~0% before).
   That's the 90% soft envelope working as designed, but it says the policy is
   operating at the edge of its trained envelope from this pose. Worth
   understanding before pushing speed.

**Housekeeping:**
7. **The enable-grep invariant is stale.** `grep -rn "\.enable(" oscbf/robot_ops/
   oscbf/dual_arm/` hits `dual_env.py:276-277` (env-interface delegation) and
   `dual_enable.py:93,126` (inside the gated `dual_gated_enable`). Pre-existing,
   not introduced this session. Spirit holds — everything is behind a gate — but
   the invariant text predates the dual stack and should name `dual_gated_enable`
   as a sanctioned site.
8. **The fork has no git repo.** Nothing here is versioned. `HANDOFF_MASTER.md`
   (07-16) still exists only in `~/Downloads`.
9. `record`'s Ctrl-C produces a raw traceback instead of saving what it has.
10. A3's analysis scripts live in the session scratchpad, not the repo. Worth
    keeping if the deflection interpretation needs re-deriving.

---

## 7. Operator quick reference

```bash
conda activate oscbf && cd /mnt/data/oscbf-piper-fork
source tools/piper-can-aliases.sh          # canoff = kill BOTH arms

python -m oscbf.dual_arm.can_ports         # verify mapping (read-only)
python -m oscbf.robot_ops connect
python -m oscbf.dual_arm.dual_enable       # arms SAG on first enable — support them
python -m oscbf.dual_arm.dual_home --mode dry
python -m oscbf.dual_arm.dual_home --mode live

python -m oscbf.dual_arm.dual_policy_record_replay record \
    --target-pos 0.325 -0.175 0.35 --duration 20 --from-real --out traj_v5.npz

python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode sim --from-real
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode dry
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode live

python -m oscbf.robot_ops off --can-port can1
python -m oscbf.robot_ops off --can-port can0
```

**Traps that are still traps:**
- The sim preview cannot see firmware encoder zeros. Re-record after any re-zero.
- Serial resolution pins the adapter, not the arm. Re-cabling inverts it silently.
- `zed_mirrored=True` on the right arm STAYS. The 07-23 re-zero fixed the encoder
  frame; it did not un-flip the physical 180° bracket. Both were real at once.
- `clear_joint_errors` is a method on a `PiperInterface` object, not a port string.
