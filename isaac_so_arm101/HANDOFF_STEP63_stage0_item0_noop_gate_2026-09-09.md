# STEP63 — STAGE-0 item 0: the NO-OP GATE passes, and the reference choice is the test

**2026-09-09, `dev/hw-mainset`, HEAD `c89c7ca48`.** Stage-0 item 0 only. No Stage-0 code written yet:
the ray-band parameter, direct reset, right-arm logging and the N=1 reset fix are all still to come,
by the operator's sequencing.

---

## 1. Result: PASS

`ap31/radial/bitid_default_seed12345` (`--mode sweep`, 128 envs, seed 12345, A 0.30, wall-aware, K=3,
spec placement) re-run on today's code:

```
arrays + scalars compared: 84
PASS -- every array and scalar identical
```

Every element of `per_env.npz`, `radial.npz`, `wall_exec.npz` and every scalar of `ap1_osc.json` is
bit-identical to the frozen cell. The `--leaf-place` addition (STEP62 §10) perturbs nothing on its
default path, which is what the gate exists to establish.

## 2. The second reference, and why its two diffs are not perturbations

`ap1c/wall_j6free_A0.30_seed12345` — the STEP50 cell the brief names first — reports exactly two
differences, both ADDITIVE:

* `json[range_setpoint]` — absent in the reference, present now;
* `radial.npz` — written now, absent there.

Commit `14d932461` (STEP52/53, the 3-D action contract) touched `ap1_osc.py` on **2026-09-07 13:50**.
The STEP50 cell's `ap1_osc.json` was written **2026-09-06 18:36** — before it; the bitid cell
**2026-09-07 17:13** — after it. The reference simply predates the two output fields. **Every array
both directories contain is identical**, which is the substantive claim.

## 3. Why NOT the AP-3.4 D4 cell

The brief offers it as an alternative. It is `--mode ap2`, and `ap1_osc.py:533` installs the student
for `latch`/`ap2` and nothing else. With the student rendering in the loop the cell is **not
bit-reproducible**: the driver closes on the student's claims and a sub-percent render difference
compounds over 300 steps. Measured in this session, same config, same seed, twice: env 1's drive-vf max
**0.924 vs 0.859**, first frame ≥ 0.90 at **k+287 vs never**. Array-for-array on an ap2 cell measures
the renderer, not the code change.

A sweep cell has no student in the loop, which is precisely why it is the valid gate.

## 4. The tool

`scripts/rsl_rl/stage0_noop_gate.py REF NEW` — compares every array in every shared `.npz`
element-for-element (exact, NaN-aware) plus every `ap1_osc.json` scalar, skipping only `wall_clock_s`.
**It refuses a reference whose mode is not `sweep`**, so the ap2 trap of §3 cannot be walked into later.
UNCOMMITTED, with the two STEP62 files.

## 5. Sim shown alongside (N=1, one leaf on the ray, seed 12345, viewer)

`start_vf 0.288` (inside the pinned training band), true exit **k+137**, `(p)` stop **k+155**, held to
the end. Success@150 = 1 here.

**The same config headless earlier in the session gave true exit k+180 and success@150 = 0.** Same
seed, same flags — the ap2 non-reproducibility of §3, now visible on the metric the operator pinned.
It is the concrete argument for the operator's item-4 decision: `success@150` is a speed metric whose
per-episode value is not stable at N = 1, and only the 128 x 3 pooled figure carries a claim.

Also logged in that episode: a **false exit at k+147 at true vf 0.976** — the 3-claim diagnostic
detector firing 10 steps after the true exit, on a genuinely clear view. Per the operator's
clarification it terminates nothing; only `(p)` does. Recorded so the Stage-0 bucket definitions keep
the two apart.

## 6. Standing observation for item 1

Reset vf **0.853** vs take-over vf **0.288–0.296** on the same fixed leaf, across three seeds now. The
90-step settle moves the camera far enough to change the problem class between acceptance and start —
the uncontrolled sampler item 1 removes. Under direct reset the acceptance frame IS the start frame and
the band binds on the state the driver inherits.

## 7. Wall clock

Gate cells 115 s and 88 s (128 envs, 1050 steps). Viewer demo 41 s of rollout at real time x 2.
MemAvailable fell to **891 MiB** during the 128-env cells with a desktop session up — they fit, but
nothing else may run beside them.
