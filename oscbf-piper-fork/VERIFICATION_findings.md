# Verification findings — dual-arm stack

**Date:** 2026-07-27
**Scope:** Part A of `CC_PROMPT_verify_and_harden.md`. Read-only investigation;
no repo code was changed to produce this. The one sim run used for A3 is
`--backend sim` equivalent (PyBullet, no CAN, no GUI) and touched no hardware.

**Note on required reading:** `CALIBRATION_REPORT_j6.md` is NOT in the fork root
as the prompt states — it exists only at `~/Downloads/CALIBRATION_REPORT_j6.md`
(2026-07-23). It was read from there. Worth copying into the fork root, since it
is the authoritative record for the j6 work and the fork has no git history.

---

## A1. Does `--from-real` actually read the real arms?

**Verdict: explanation (i) — a telemetry race. The code does read hardware.**
Explanation (ii) is refuted.

### The path

`cmd_record` → `dual_policy_record_replay.py:113-114`:

```python
if args.from_real:
    apply_to_args(args)                                    # :113
    q_init_left, q_init_right = _read_real_poses(...)      # :114
```

`_read_real_poses` (`:89-100`) genuinely opens CAN and reads:

```python
r = piper_interface.PiperInterface(can_port=port)   # :95
for _ in range(10):        # warm up cached reads     :96
    r.get_joint_positions()                         # :97
poses.append(np.asarray(r.get_joint_positions(), float))   # :98
```

There is no default-value fallback anywhere on this branch. The defaults
(`Q_DEFAULT_LEFT/RIGHT`) are only reachable on the `else` at `:115-116`, i.e.
when `--from-real` is *not* passed. So hardware is read.

### Why it returns zeros

`get_joint_positions()` is a **cached, non-blocking accessor**, not a wire read:
`piper_control/piper_interface.py:532` → `:543` `arm_msgs = self.piper.GetArmJointMsgs()`,
which returns the SDK's last-received message struct. The struct is zero-filled
until CAN frames land.

The warm-up loop at `:96-97` therefore does nothing useful: ten iterations of a
cached property read complete in microseconds, all returning the same
not-yet-populated struct. There is **no sleep, no retry, no validation** — the
loop provides the appearance of settling without any of the substance.

### The 3-joint boundary confirms it

The Piper reports joint feedback in two CAN frames (j1–j3, j4–j6). Observed in
the 2026-07-27 record run:

```
[record] can1 current q = [-0.1195  0.0269 -0.1005  0.  0.  0.]   <- frame 1 only
[record] can0 current q = [0. 0. 0. 0. 0. 0.]                     <- neither frame
```

and, minutes later from the same code path, both fully populated:

```
[record] can1 current q = [-0.1195  0.0269 -0.1005  0.  0.253  -0.5222]
[record] can0 current q = [-0.1206  0.0258 -0.1041  0.  0.2587 -0.5208]
```

Same code, same arms, different result, with partial fills breaking exactly at
the frame boundary. That is a race signature; a defaults bug would be
deterministic and could not produce a partial vector.

### What gets seeded, and the downstream cost

Whatever `:98` returns is passed straight to `make_dual_env(..., q_init_left=...)`
with no plausibility check. When the read is all-zeros the sim starts at
all-zeros — which is **outside the 90% joint envelope** (j2/j3's envelope
excludes 0). The filter then spends the first ~1.2 s dragging the arms inside,
and that transient is recorded. This is the direct cause of the
`first 118 steps ... outside the joint envelope - skipping` message on every
replay of `traj_v3.npz`: ~12% of each recording is wasted correcting a bad seed.

### Reference implementation for the fix

`zero_j6.py:50-62` (`_warmup_reads`) already does this correctly — `n >= 5`
reads with `time.sleep(settle=0.02)` between them — and its callers validate:
all-zeros rejection at `:91-94`, stability (`std > 0.005`) at `:95-99`. That is
the pattern B1 should lift into a shared helper.

---

## A2. What does `[can_ports] explicit override` mean?

**Verdict: the message is inaccurate. No operator override occurred. The values
are correct; only the wording is wrong.**

### Where it comes from

Resolution runs **twice** per real-backend invocation:

1. `cmd_replay` calls `apply_to_args(args)` (`dual_policy_record_replay.py:316`),
   which resolves by serial and **writes the concrete names back onto `args`**
   (`can_ports.py:129`, via `resolve_can_ports` at `:73`). Prints
   `resolved by adapter serial` (`:110`).
2. Those now-non-`None` names are passed to `make_dual_env("real", can_port_left=...)`
   → `DualPiperRealEnv.__init__` calls `resolve_can_ports` again
   (`dual_env.py:194-197`). Both arguments are now non-`None`, so it takes the
   `if explicit_left and explicit_right:` branch (`can_ports.py:82`) and prints
   `explicit override` (`:84`).

So the second line is the first line's own output being re-read. Functionally
harmless — identical values, no behavioural difference — but the wording asserts
operator intent that did not exist. On a log line whose entire job is to let an
operator confirm arm assignment before motion, that is a real defect: it trains
the reader to ignore the distinction between "resolved" and "overridden", which
is exactly the distinction that matters when someone *has* passed a stale flag.

### Serial storage and matching

- Serials live in `ARM_SERIALS` (`can_ports.py:41`), mapping serial → `"left"`/`"right"`.
- Discovery reads `/sys/class/net/<iface>/device/../serial` (`:65`) for every
  interface whose name starts `can`/`slcan`; non-USB CAN controllers have no
  such file and are skipped.
- **Unknown serial:** not matched into `by_arm`, so the
  `len(left)==1 and len(right)==1` test fails and `resolve_can_ports` raises a
  `RuntimeError` listing the serials it did see, the registered table, and four
  remedies. It does not fall back or guess. Verified by pointing `SYS_NET` at a
  nonexistent path.

### Cable-swap failure mode — CONFIRMED as implemented

The serial identifies the **USB adapter**, not the arm. Nothing in the
resolution path reads anything from the robot. If the two CAN cables are moved
between adapters, `resolve_can_ports` returns a confidently inverted mapping and
prints `resolved by adapter serial` exactly as it does when correct. The udev
rule (`tools/70-piper-can.rules`) has the identical exposure, for the same
reason. This is documented in both files, but documentation is the only guard.

### Could a runtime check catch an inversion?

**Not passively, over CAN.** There is no arm-unique identifier exposed:
`piper_control` offers `get_piper_protocol_version` / `get_piper_sdk_version` /
`get_piper_firmware_version` (`piper_interface.py:949/953/963`) and the SDK
`GetPiperFirmwareVersion` (`piper_interface_v2.py:1589`) — both arms report the
same `1.6.post5`, so none discriminate. No serial-number read exists.

Options, honestly ranked:

| Approach | Read-only? | Verdict |
|---|---|---|
| Physical labelling + mirror check after re-cabling | yes | **The practical answer.** Already the documented procedure. |
| Firmware/protocol version | yes | Useless — identical on both arms. |
| `get_joint_efforts()` (`piper_interface.py:580`) — the left arm carries the ZED, so holding effort at a matched pose should differ | yes | Plausible but **unvalidated and load/pose-dependent**. Would need a calibration pass before it could be trusted; not recommended on current evidence. |
| Command a small motion on one arm, see which reports it | **no** | Definitive but requires motion; only acceptable as a gated operator check, never automatic. |

Recommendation: do not add an automatic check on current evidence. Keep the
invariant physical (labels) and procedural (mirror check after re-cabling).

---

## A3. Is the CBF limiting the policy's final approach?

**Verdict: REFUTED — but the premise behind the question is also wrong.**
The ~0.086 m endpoint is a `--duration 10` truncation artifact. Its match to
the trained error (~0.084 m) is coincidence.

### Method

Sim-only replication of `cmd_record`'s loop with per-step logging of `qdot_des`
(pre-filter), `qdot_safe` (post-filter), deflection, and right-EE distance.
Seeded to the poses A1 shows the last `--from-real` read actually returned
(left `[-0.1195, 0.0269, -0.1005, 0, 0, 0]`, right all-zeros).

**Replication is exact: final distance 0.0859 m vs the recorded 0.0859 m.**

### Is the filter active during `record`? Yes

`dual_policy_record_replay.py:175` applies `safety_filter` on every step of the
record loop — the recorded motion is CBF-filtered by construction.

### Does deflection rise as the EE approaches? No — it falls

| t (s) | EE dist (m) | \|qdot_des\| | \|qdot_safe\| | defl |
|---|---|---|---|---|
| 1.0 | 0.2768 | 24.65 | 0.5196 | 24.27 |
| 5.0 | 0.1704 | 21.21 | 0.4749 | 20.83 |
| 9.0 | 0.0958 | 16.09 | 0.3988 | 15.82 |

`corr(dist, defl) = +0.940` — deflection *decreases* as the EE closes in. Max
deflection occurs at t = 0.2 s (start transient), not at the approach. The
filter is not progressively blocking the endgame.

### The real limiter: the recording ends before convergence

Extending the same run to 40 s (sim only):

| t (s) | 9 | 10 | 11 | 13 | 16 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| dist (m) | 0.0958 | **0.0858** | 0.0676 | 0.0656 | 0.0541 | 0.0561 | 0.0593 | 0.0572 |

At t = 10 s the EE is still closing at ~1 cm/s. True convergence is **~0.055–0.058 m
around t ≈ 15–16 s**, after which it sits in a shallow limit cycle (the
bang-bang behaviour the `--ema` option exists to damp). So `--duration 10` cuts
the motion off mid-approach, ~3 cm short of where the policy actually settles.

### The finding that matters most: "deflection" is dominated by velocity saturation

Across the whole run `|qdot_des|` is **8–25 rad/s** while `|qdot_safe|` is
**0.19–0.52 rad/s**. The filter removes ~97–98% of commanded magnitude on
**100% of steps**. At t = 1.0 s, `|qdot_safe| = 0.5196` = `0.15 × √12` exactly —
all twelve joints pinned at `qdot_max`.

Almost none of that is safety-barrier activity. The v3 policy emits saturating
position targets, `qdot_des = K_BRIDGE·(q_des − q)` is consequently enormous,
and the dominant term in the filter's response is the `qdot_max` box constraint,
not the table / joint-limit / self-collision / inter-arm barriers.

**Consequence for every deflection number in the logs:** the aggregate
deflection metric conflates benign velocity clamping with genuine barrier
activity, and during `record` the benign term swamps the signal entirely.
Replay is a different regime — there `qdot_des = K_TRACK·(q_ref − q) + qdot_ff`
(`:406`) is small, so the reported 0.245 rad/s is a much larger *fraction* of
command and does mostly reflect barrier work. **Deflection magnitudes are
therefore not comparable between `record` and `replay`,** and neither is
interpretable without per-barrier attribution. This is independent motivation
for B4, and B4 should be treated as raising the value of every other
deflection-based diagnostic rather than as cosmetic logging.

### Recommendation

Not a code fix: re-record with `--duration 20` (or `--stop-dist 0.06 --ema 0.3`)
if a converged trajectory is wanted. The current `traj_v3.npz` is valid and
live-verified — it is simply a truncated approach, not a converged reach.

---

## Summary

| | Question | Verdict |
|---|---|---|
| A1 | `--from-real` race or defaults? | **Race (i).** Hardware is read; the warm-up at `:96-97` has no sleep and no validation, so it settles nothing. Bad seeds cost ~12% of every recording. |
| A2 | `explicit override` accurate? | **No.** Double resolution; second pass misreports the first pass's output as operator intent. Values correct, wording wrong. Cable-swap exposure confirmed real, with no passive CAN-side detection available. |
| A3 | CBF limiting final approach? | **No** (`corr = +0.940`, deflection falls on approach). The 0.086 m is a `--duration 10` truncation artifact; true convergence ~0.055 m at t ≈ 15 s. Separately: aggregate deflection is dominated by velocity saturation, not barriers. |

### Part-A findings that change the Part-B plan

1. **B1 is confirmed necessary** and its scope is larger than "warm-up": the
   guard must also reject implausible seeds, since an all-zeros seed is silently
   accepted today and costs 12% of each recording.
2. **B4 rises in importance.** A3 shows the current aggregate deflection metric
   is not a usable safety signal during `record`. B4 is what makes it one.
3. **A2 adds a small fix not in the prompt:** the misleading `explicit override`
   line should say what actually happened (resolve once, or distinguish
   "explicit" from "already-resolved").
4. **B3's threshold is well-supported by data.** Observed-normal live track_err
   is ≤0.05 rad; the 07-23 failure reached 1.049 rad. The prompt's 0.15 rad sits
   ~3× above normal and ~7× below the failure — a sound choice.
