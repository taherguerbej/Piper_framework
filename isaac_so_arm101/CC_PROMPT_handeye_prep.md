# Task: Hand-Eye Calibration Prep — Verify Tooling, Produce a Runbook

## Context
Hand-eye calibration is the top open item: `scripts/hw/collect_handeye.py` has never been
run — no `.npz` output exists anywhere. It is the only thing that can close the ~2.5 deg
orientation blind spot the sim depth test cannot see (see
`HANDOFF_depth_test_2026-08-17.md` §2), and the only thing that can confirm with a real
6-DOF measurement what the camera-constant investigation settled by physical evidence
(tape measure + GUI + render). This session's job is to get the tooling to a verified,
dry-run-proven state and hand back a runbook. **Not to run it.**

Read first: `HANDOFF_depth_test_2026-08-17.md`, especially §7b (why the camera constant is
correct and closed) and §7 item 0 (the joint-feedback prerequisite, which is step 4 below).

## Hard rules
- **No hardware execution.** Nothing to the Jetson, the ZED wrapper, or the CAN bus
  (`can0`). No arm motion, no live camera streaming, no `robot_ops` enable/home commands.
  This session verifies and, if needed, completes code. Taher runs the capture himself.
- Do **NOT** reopen the camera-constant question. `ZED_OPTICAL_OFFSET_POS/QUAT` and
  `geometry.py::T_link6_optical` are confirmed correct (closed 2026-08-17, physical
  evidence). Do not modify them, do not re-derive them, and do not treat hand-eye's output
  as license to "fix" them.
- **Two transforms, different masters — the rule this whole task exists to respect.**
  Hand-eye's output (`T_link6_cam`) goes into the **estimator's** runtime TF only. It must
  never overwrite or feed back into `geometry.py::T_link6_optical` or the training env's
  camera-pose observation — those stay nominal, matching what the policy trained against.
  If `collect_handeye.py` or `calibration.py` writes its result anywhere near those files,
  that is a bug to flag, not a place to write to.
- Do NOT touch `scripts/analysis/*` (validated depth-test artifacts) or anything under
  `oscbf/robot_ops/` beyond reading it for integration reference.
- If arm motion sequencing is needed to design the capture procedure, describe it in the
  runbook for Taher to execute. Never simulate-then-assume it transfers; hardware motion
  planning is Taher's judgment on the day, not a canned script.

## Steps

1. **Build-status audit.** Check `scripts/hw/piper_reader.py`, `camera_source.py`, and
   `collect_handeye.py`: do they exist, are they complete, do they import cleanly, do they
   have tests? Report the actual state — do not assume "spec'd" meant "built".

   For `piper_reader.py`, confirm what units the installed Piper SDK reports joint values
   in. This is a recorded landmine (most SDK versions use 0.001-degree units) — verify
   against the installed version, do not assume. **Note:** `piper_sdk` is installed ONLY
   in system python3.10 (`~/.local/lib/python3.10/site-packages/piper_sdk`), not in
   `isaac_so_arm101/.venv`. Read the SDK source or use system `python3`; the repo venv
   will ImportError.

2. **Run the perception test suite** (pure numpy/cv2, no hardware):
   `env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/perception/tests/ -q`
   Baseline is **23 passed** across five files, of which `test_calibration.py` is only
   **4** (detector 3, estimator_e2e 4, fk 4, geometry 8). Report the count. Do not read
   "23" as `test_calibration.py`'s own number and conclude tests vanished.

   Then judge the coverage rather than just the colour: 4 tests is thin for AX=XB plus a
   three-method Tsai/Daniilidis/Park cross-check plus the pose-set diversity checker. This
   is the code that produces the number that will override sim. **Adding real coverage
   here is a better use of this session than extra runbook prose** — e.g. a known-answer
   AX=XB round-trip, a noise-injection case, a degenerate/coplanar pose set that must be
   rejected. Report what you added.

3. **Verify `collect_handeye.py` against its spec:**
   - interactive capture with a stillness gate and a reprojection-error gate
   - live pose-quality report as poses are collected
   - calls the rotational-diversity checker and warns when the pose set is too
     translation-heavy (target 15–20 poses: wrist roll/pitch around a fixed board, NOT
     translating the camera past it)
   - solves and reports all three methods plus their pairwise disagreement

   **Correction to the priors, important.** Earlier drafts of this task said to cross-check
   against "both priors: the analytic constant and the (known-wrong) URDF-chain value".
   That is now stale: `urdf_chain_T_link6_optical()` (`collect_handeye.py:62`) parses
   `dual_piper.urdf` at runtime, and that file received the `-1.5708` mount fix on
   2026-08-14. The two priors are now **the same number** (0.0026 mm / 0.00035 deg apart),
   so the comparison prints one value twice and proves nothing.

   Do this instead:
   - keep **one** nominal prior (they are the same transform now — say so explicitly in
     the output rather than implying two independent references)
   - add the **pre-flip** transform as a *negative* control:
     `pos (-0.079498, 0.005355, 0.061)`, `quat (0.653282, -0.653282, 0.270597, -0.270597)`
     wxyz. If the solved `T_link6_cam` lands nearer this than the nominal, something is
     badly wrong and the run must fail loudly rather than be reported as a result.
   - fix the stale docstring at `collect_handeye.py:18`, which still promises "the known
     ~2.6 cm Z gap between these two priors". That gap no longer exists.

   If any spec point is missing or stubbed, complete it — code only, still no hardware.

4. **Joint-feedback integrity guards — the highest-consequence item, do not skip.**
   There is an OPEN bug where `reset_arm()` induces all-zero or frozen-constant joint
   feedback (see the `piper-encoder-zeros-lost` thread). `is_arm_still`
   (`collect_handeye.py:83-90`) accepts a sample iff two `read_joints_rad` calls 0.2 s
   apart differ by less than eps — **a frozen encoder passes that gate maximally.** The
   failure mode is indistinguishable from an ideal sample.

   `calibration.pose_set_quality` is only a partial backstop: it requires max pairwise
   rotation >= 60 deg, so a TOTAL freeze fails loudly, but partial corruption (some joints
   live, some stale) yields plausible diversity and a confidently wrong `T_link6_cam`.
   Since this measurement exists to be the authority that overrides sim, a silently wrong
   result is worse than no result.

   Add, with tests:
   - reject an all-zero `q` outright
   - require each accepted sample's `q` to differ from every previously accepted one by
     more than a threshold (a genuinely new pose must move some joint)
   - persist raw per-sample `q` into the output `.npz` so a bad session is diagnosable
     afterwards instead of being a mystery

5. **Prove the pipeline end-to-end without hardware.**
   `--dry-run` **already exists** — `run_dry_run()` at `collect_handeye.py:155`, using
   `perception/synthetic.py`, exercising accept/reject + solve and asserting both rejection
   paths. Its bugs were fixed in an earlier session. **Do not rebuild it.** Run it, show
   the output verbatim, and extend it only where it fails to cover something — in
   particular it should now also cover the step-4 guards and the step-3 negative control.

6. **Physical setup spec.** State explicitly, not from memory: ArUco board size, DICT type
   (match what `detector.py` actually expects — read it), rigidity/mounting requirement,
   and roughly where in the workspace it must sit to be reachable through 15–20
   rotationally diverse wrist poses without approaching a joint limit or a wall.
   Reference the recorded j6 travel limits and the LEFT-arm j6 clamp if relevant.

7. **Write the runbook**, for Taher to execute: power-up sequence, which `robot_ops`
   commands to use for enable/home, how to jog through the pose set, what the live
   pose-quality report shows and when to stop vs redo a pose, what a step-4 guard
   rejection looks like and what to do about it, and the exact command to trigger the
   solve once capture is done.

## Definition of done
- [ ] Build status of all three `scripts/hw/` files reported explicitly, including the
      confirmed SDK joint-unit finding and how it was confirmed
- [ ] Perception suite run, count reported against the 23 / 4 baseline; added calibration
      coverage reported
- [ ] `collect_handeye.py` verified against spec point-by-point; gaps completed
- [ ] Priors corrected: one nominal + pre-flip negative control; stale `:18` docstring fixed
- [ ] Step-4 joint-feedback guards implemented and unit-tested
- [ ] Existing `--dry-run` executed, output shown, extended to cover the new guards
- [ ] Confirmed **by reading the code**, not assuming, that calibration output only ever
      targets the estimator's TF — never `geometry.py`, never the training constant
- [ ] ArUco board spec stated explicitly
- [ ] Runbook handed back; no hardware touched this session

## Out of scope
- Actually running the calibration on hardware
- Any change to `geometry.py`, `ZED_OPTICAL_OFFSET_*`, or the training env constant
- v4a training debugging
- ZED renderer Phase 3
