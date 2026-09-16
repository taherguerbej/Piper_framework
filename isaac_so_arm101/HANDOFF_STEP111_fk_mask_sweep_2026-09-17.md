# STEP111 — FK-mask sweep on the vel15 line: NO CANDIDATE. Relaxing the radius gains +1 correct stop on circle at every radius (Tango includes 0) and converts timeouts into FALSE stops (B 30 → 36); the mask is correctly sized at 0.04 on this evidence

**2026-09-17 00:05–00:30, offline-exact, 0 GPU. Governed by `FK_MASK_PREREG_2026-09-16.md` (`537ead341`) + amendment 1 (`e27b500ab`, sha
`591cdfd8…`, committed before any radius was computed). Data: the frozen vel15 comparator rows (circle, random × 22345–7) and the STEP110
A/A repeats — 12 cells, both drivers open-loop, so every radius is exact (§1). Scripts and records in
`oscbf-piper-fork/artifacts/fk_mask_2026-09-17/` (`fk_reconstruct_check_vel15.py`, `fk_sweep.py`, `reconstruct_check.txt`, `sweep.txt`,
per-decision `d_link` in `dlink/`).**

## 0. Gates
- Reconstruction: `fk_clear` at r = 0.04 rebuilt bit-exactly from stored arrays on **12/12 cells (46,080/46,080 rows each)**.
- `claim == c_hat ≥ 0.90 ∧ border_px ≥ 20 ∧ fk_clear` holds exactly on every cell (asserted).
- Control replay (r = 0.04) == the live stops on all four rows: **0 unexplained mismatches**, 1 reset-edge residual per row (the known form).
- Superset: 0 violations at every radius (each candidate fires at or before the control on every control-stopped env).

## 1. The sweep (A = correct stop at 300 under `acceptance_v2` with the candidate mask; pooled over 3 seeds)
| r | circle-orig A (ΔA, B) | random-orig A (ΔA, B) | circle-rep | random-rep | circle Tango95 vs control | false-stop `e_lat` max | class STOPs (their max `e_lat`) | verdict |
|---|---|---|---|---|---|---:|---|---|
| **0.040** | **168 (—, 30)** | **140 (—, 27)** | 168 | 140 | control | 8.4 mm | 0 | CONTROL |
| 0.035 | 169 (+1, 33) | 141 (+1, 29) | 169 (+1) | 141 (+1) | [−0.0098, +0.0165] | 14.7 mm | 10 (14.7 mm) | fails |
| 0.030 | 169 (+1, 34) | 143 (+3, 29) | 169 (+1) | 143 (+3) | [−0.0098, +0.0165] | 14.7 mm | 12 (14.7 mm) | fails |
| 0.025 | 169 (+1, 35) | 144 (+4, 29) | 168 (+0) | 144 (+4) | [−0.0119, +0.0181] | 14.7 mm | 14 (14.7 mm) | fails |
| 0.020 | 168 (+0, 36) | 144 (+4, 29) | 167 (−1) | 144 (+4) | [−0.0159, +0.0159] | 14.7 mm | 16 (14.7 mm) | fails |
| 0.015 / 0.010 / 0 | 169 (+1, 36) | 144 (+4, 29) | 169 (+1) | 144 (+4) | [−0.0136, +0.0196] | 14.7 mm | 16 (14.7 mm) | fails |

- **Every-row criterion fails at every radius on the primary:** the circle row gains +1 (or 0 / −1 on the repeat), inside the vel15 A/A band
  (±0.99 pp per driver, STEP110) and far from the +6/384 support floor. Random gains +1 … +4 (Tango [−0.003, +0.028] at best — includes 0).
- **Both hard vetoes pass at every radius** (false-stop `e_lat` max 14.7 mm, no stop > 30 mm; the re-admitted failure-class stops have `e_lat`
  ≤ 14.7 mm). The gain is not vetoed away — there is no gain to veto.
- **DECISION (§6, no-winner branch): the mask is correctly sized at 0.04 on this evidence.** No confirmation cells; no `acceptance_v2.1`; the
  comparators 168 / 140 stay pinned and the RL-experiment re-pin clause (amendment 1 §5) does not fire.

## 2. Why the decision-level over-refusal does not reach the episode
- The recovered population is real and accurate: at r = 0.035, **1,661 true-clear decisions** refused only by FK are re-admitted, all in the
  margin-only regime [0.03, 0.04), `e_lat` 3.2 / 8.4 / 11.1 mm (p50/p95/max); at r = 0 the total is 5,590 with the grazing regime adding a
  456 mm tail. The 0.15-line figure (7,167 decisions, 2.9 mm) has its vel15 counterpart.
- But they sit on envs that stop anyway, or on timeouts that do not hold clear: of 186 circle timeouts, 33 are ever true-clear, **8** hold
  FK-only-refused true-clear frames, **7** form a 10-run with the mask off and stop — **1 correct, 6 false** (B 30 → 36). The runs mix clear and
  through-arm frames; the mask is refusing views that do not stay clear through the hold, which is what a false-stop guard is for. Random:
  6 new stops, 4 correct, 2 false.
- **A D2 cost the stop endpoint does not see:** with the mask relaxed, the failure class (student claims, true vf < 0.90, link within 0.04 m)
  becomes claimable on 1,211 (r = 0.035) … 4,706 (r = 0) driving decisions with per-row estimates up to **870–1,078 mm** off — the STEP25
  class. Those are claim frames, i.e. eligible for the BEST store (top-3 `c_hat` among claims). The mask protects the store, not only the stop.

## 3. What this closes and what is next
- The "FK mask over-refuses 7k well-localised frames = next lever" reading (STEP99) is **closed as a non-lever at the episode level** on the
  vel15 line: frames yes, episodes no. Standing: the 22 FK-recoverable held-clear timeouts of the 0.15 critic sizing do not exist here.
- Per §6: the border margin (live-only) is the next geometric lever; the store rule (D2 component, offline-sizeable) is the other. The
  comparators are unchanged, so the `first_stop_v1`-on-vel15 rows and the vel15-RL pre-registration can proceed on the pinned acceptance layer.
