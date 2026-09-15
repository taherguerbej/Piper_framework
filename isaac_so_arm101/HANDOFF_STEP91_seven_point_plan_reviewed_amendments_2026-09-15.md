# STEP91 — The operator's seven-point plan (finish seed 1 → validate under V-HALT → memory-length controller test → privileged actor → smallest student change → SEARCH→BEST→return→verify → v5-R handover contract), reviewed: adopted with six amendments, nothing launched

**2026-09-15 evening, HEAD `62c772abd`, nothing committed, no GPU run. Verified for this step: `ap1_osc.py` has `--mem-window`
and `--mem-floor` but NO switch to feed the memory/cue drivers `vf_hat` (both read `LOG["vf"]`, the true label, at ~905); that
branch is the CPU work for item 3.**

## 1. Verdict per item

| # | item | verdict | amendment |
|---|---|---|---|
| 1 | seed 1 + CPU prep | agree; registered obligation | the "remaining audit limitation" left after STEP90 is the first-uninterrupted-episode window restriction; minor, add to v2 |
| 2 | validate under V-HALT | agree on the rule; disagree on the label | the superiority criterion IS PHASE_B §1 G1 unchanged; what V-HALT amends is §8 items 4–5 ("all 18 mandatory, a RESULT cannot halt"). Write it as that, date-stamped, BEFORE the random row or any policy row is produced on 22345–7. It converts the grid to "gated on its first configuration"; the five other configs then never answer the weight question — say so in the amendment |
| 3 | short vs ~1 s memory controller | agree; first diagnostic | ONE axis = window length, same rule, same source. `memory --mem-window 30` vs `--mem-window 4` (a 30-row LSQ on 3 rows is rank-deficient, so the "short" arm is W=4 with the same floor, plus the existing `cue` driver as the 100 ms-rule reference), both on `vf_hat`, vs circle, validation pool, 3 seeds, paired Tango. Pre-register: long > short > ≈ circle. Note the floor: vf_hat passed the 1.0 /m floor on ~100 % of rows in STEP90, so the long arm follows noise on ~half its rows by construction — that is the honest deployable version, do not add hysteresis in the same cell |
| 4 | privileged actor | agree | its own root + plan (an obs-spec change is a pinned-file change); true occluder geometry + true vf into the ACTOR only; stop rule untouched; one 3.5 h session |
| 5 | smallest student change | agree | order: strided stack (e.g. 8 frames × stride 4 ≈ 1 s, no new algorithm) before GRU; the STEP85 §1c heading-space entropy defect must be fixed before ANY new training, or the grid reads are uninterpretable; item 5 is a new pre-registration (Phase D′) with the confirm chain re-run |
| 6 | SEARCH → BEST → return → verify → refine | agree, and it is the right reframing: it targets the 15 % clear-never-stopped and the 26–37 % never-clear that no driver touches | (a) BEST must be scored on a HELD window (≥ 10 frames, as the contract already does), never a single-frame argmax — vf_hat overshoots (22–30 % of well-localised true-clear estimates fail the 1.036 upper gate), so a single-frame BEST is a noise peak and verify will fail systematically; (b) return = joint-space (store q, command q under the same executor) not task-space; the store/leave/return/re-score test is one Isaac cell and should be pre-registered as its own contract (v2), NOT as an edit of `first_stop_v1`; (c) HOLD stays a deterministic supervisor, not an action-space change |
| 7 | handover validated with v5-R | agree; the machinery exists (STEP41: reach 128/128, end error 2.4–2.9 mm behind the latched gate; base-frame stability test) | prediction to register: "usable" below vf 0.90 will be bounded by RANGE error, not bearing (bearing survives occlusion at 2.9° on HIDDEN in-frustum, range does not); so the handover rule will land on a range-error/confidence criterion plus the 20-px border margin, and reach success is the endpoint |

## 2. Order and budget (GPU serial)

seed 1 (3.5 h) → §6.1 readout commit → V-HALT amendment written → random row on 22345–7 (≈ 5 min) → `validate wd1_wt0` (≈ 20 min)
→ item 3 (3 drivers × 3 seeds ≈ 15 min) → item 4 (3.5 h) → item 6(a) return test (one cell) → item 5 only if item 3 says long > short.
Items 6–7 contract writing is CPU and can start now. Bound it as two sprints: Sprint 1 = items 1–3 (one operator day) → decision;
Sprint 2 = 4–5 or 6–7 depending on that decision.

## 3. CPU work available while seed 1 trains (on request)

`--vf-source {true,hat}` for the memory and cue drivers + no-op gate; the V-HALT amendment text; the item 3 pre-registration with
the prediction above; the §6.1 readout; the BEST/return contract draft (v2); the first-episode restriction in the v2 audit.
Hand-back line unchanged (STEP89 §13).
