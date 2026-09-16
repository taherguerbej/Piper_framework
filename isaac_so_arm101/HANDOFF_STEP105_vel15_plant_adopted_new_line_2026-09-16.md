# STEP105 — The joint-4 plant fix: `velocity_limit_sim` 0.15 → 1.5 confirms the documented mechanism (joint-4 envelope excursions 84 → 0, return reached 88 → 135 on the same scenes) but shifts the search beyond the floor; the pre-registered rule said DO NOT ADOPT as a drop-in, the operator ADOPTED it as the plant of a NEW line

**2026-09-16 18:24–18:40. `D2_PLANT_VEL15_PREREG` (`a5232d467`). 6 cells into `p3_results/d2_1c_vel15_2026-09-16` (frozen roots untouched; harness
byte-identical to the tag, default-task no-op gate PASS). Comparison `plant_compare.py` → `plant_compare.txt`.**

## 1. Result (best arm; paired per scene vs the frozen D2-1b, 138 common timeouts)
- **Mechanism confirmed**: joint 4 outside the envelope during the search **84/384 → 0/384** (falsifier threshold 20/128 per cell; observed 0).
  **STEP101 §3's "gravity beats the PD" is RETRACTED**: the cause is the implicit actuator's velocity clamp starving the corrective term
  (env cfg docstring, Stage 1g/3f); 0.0048 rad/decision was 0.15 rad/s ÷ 30 Hz.
- **Return reached 88 → 135** (Δ +47, Tango [+0.267, +0.423]); overall 183/186 timeouts (98 %); |dq| at return end p95 1.597 → 0.002 rad.
- **Search moved beyond the floor**: A 172 → 168 (−4; floor ±3), B 37 → 30, timeouts 175 → 186. The clamp-free plant follows the OSC more
  faithfully, so the search trajectories differ. **§4 clause "search A within ±3" FAILS → rule verdict: DO NOT ADOPT as a drop-in.**
- Downstream: verified ≤ 20 mm under `usable_view_v2` 79 → 96 over all timeouts, but **64 → 59 on the same 138 scenes (n.s.)** — precise return
  did not raise verification; under 0.15 many envs verified where they stopped short, under 1.5 they land on a BEST frame that was a single
  claim caught while sweeping and does not repeat at rest (44 % of reached re-verify). **The next bottleneck is the STORE rule (sustained-claim
  views), not the return.** 0 inaccurate verifies under either rule; max `e_ver` 17.2 mm.
- Under vel15 the ORIGINAL D2-1 criterion (`acceptance_v2` verify, best − inplace) is met: 13 vs 5, Δ +8, Tango [+0.004, +0.089] — descriptive.

## 2. Decision (operator, 18:4x): ADOPT `Isaac-Dual-Piper-Search-v5S-vel15` as the plant of the NEW line
Rationale on record: the 0.15 clamp is a documented plant defect (a joint running ~1 rad past its hard limit is not a robot) and D2-2 (reach)
must not be built on it. **Consequences, stated:** every registered number produced under 0.15 (Phase D, Sprint 1, `acceptance_v2`'s
confirmation, D2-1/1a/1b and the `usable_view_v2` confirmation) stays frozen as the **Phase-D-era line**; the new line needs its own
comparators under vel15 (circle + random on the validation pool, 6 cells ≈ 6 min — the first cells of the new line, before any new claim);
the D2 contracts' `known_limits` are amended to name the plant; `--task Isaac-Dual-Piper-Search-v5S-vel15` is the default for every new D2
runner. The pre-registered rule is not overridden — it said "a new line, not a fix", and that is what this is.

## 3. Next: item (2), the returning-env stop mask (plant-independent), then U-stop and D2-2 under vel15.
