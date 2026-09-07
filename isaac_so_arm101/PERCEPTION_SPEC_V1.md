# PERCEPTION SPEC v1 — what RECOVER consumes and emits

**Frozen 2026-09-07 (STEP58 / AP-3.4 B).** Scope: the **AP path** on `dev/hw-mainset`.
`freeze/sim-v1` is untouched and keeps its own student (`phaseC_seed20260902`).
Machine-readable manifest: `PERCEPTION_SPEC_V1.json` (generated from source, never hand-typed).

Everything below is measured at **K = 3 leaves**. K = 6 and K = 10 are *not* claimed.

---

## 1. The network

| | |
|---|---|
| checkpoint | `p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt` |
| sha256 | `c6dec4dc81217bfe017eb50b84e55e39fac80dbbd36df2ee3638b01d18b81de5` |
| architecture | `p4_phase_c.make_net_c(offset="ray")` — Phase C geometric head, `core_percentile` reduction, D1c ray offset. The confidence logit is the head's **existing** `head_sc` output (zero added parameters). |
| provenance | STEP46 AP-0b retrain on `datasets/p4/ap0b_leafmix_5k` (5,100 frames; leaf 0.50 / sphere 0.30 / none 0.20), 3 seeds, val-selected seed 20260901 @ step 4750 (val CLEAR median 2.2131 mm). |
| **adoption** | **This IS the frozen AP network** (decided here — see §7). |

**Input** per frame: `[R, G, B, d_norm, valid]`, 5 × 126 × 224. RGB in [0,1]; `valid = isfinite(d) & (0.01 < d < 20)`; `d_norm = (clamp(d, 0.10, 2.00) − 0.10) / 1.90 × valid`.
**Output**: keypoint `(u, v)` in pixels, surface depth `z`, confidence logit → `c_hat = sigmoid(·)`.
**Point**: `point_cam = backproject(u, v, z, K)`, camera frame.

**D1d (`mask_aware = True`)** — the deployed route. The `valid` mask handed to the head's *depth reduction* is intersected with the detected target's own red pixels, so a leaf or a link inside the disk cannot supply the depth. `u`, `v`, `c_hat` are **bit-identical** either way; only `z` moves.

---

## 2. What RECOVER consumes, per step

| field | definition | source |
|---|---|---|
| `u, v` | keypoint, pixels, in the 224 × 126 image | network |
| `c_hat` | confidence in [0,1] | network |
| `point_cam` | 3-D target point, camera frame | backprojection of `(u, v, z)` |
| `border` | `min(u, W−u, v, H−v)` px | derived |
| `live` | `c_hat ≥ T_NONE (0.10)` **AND** `border ≥ 20 px` | derived |
| **`claim`** | `c_hat ≥ T_RANGE (0.90)` **AND** `border ≥ 20 px` **AND** FK sightline clear | derived — the **gate**, §3 |
| `n_red` | red-mask pixel count, `ap1_common.red_mask_t` = batched `detect_red_blob(strict=False)` | render |
| `n_fp_hat` | the label rule's own footprint count for a target sphere at `point_cam`, `ap1_common.vf_perenv`, no occluders, live intrinsics | render + geometry |
| **`vf_hat`** | `n_red / max(n_fp_hat, 1)` where `live`, else NaN. Bias = **1.0** (no correction) | derived — the **stop signal**, §4 |
| `exec / cmd` | executed vs commanded tangential velocity, returned by the executor | executor, §5 |

`vf_hat` inherits the label's pixel quantisation: **one pixel of a 28 px footprint is 0.036 of `vf_hat`** — this quantum is what sets the upper gate in §4.

> **`vf_hat_bias` is 1.0, not 0.9899.** 0.9899 is the out-of-sample bias of the `-tracked` / `-perenv` specs (AP-3.1 item 2, AP-3.2 arm 3), which were tested and **not adopted**. The adopted denominator is the **LIVE** one. Quoting 0.9899 here would name a spec no AP number was measured on.

---

## 3. The gate (the claim)

`claim = (c_hat ≥ 0.90) AND (border ≥ 20 px) AND (FK sightline clear, r = 0.04 m)`

Each conjunct earns its place:
- **`c_hat ≥ 0.90`** — `T_RANGE`, the range-release threshold (D2c, never tuned).
- **`border ≥ 20 px`** — STEP39. Without it, frames with the target *outside* the 224 × 126 image but *inside* the 52.64° cone read `c_hat = 1.000` and claim points 15 mm–1.5 m wrong; 21 % of MOVING frames. Precision on live moving frames 0.90–0.96 → **0.988–0.999**, withholding 5 %.
- **FK sightline mask** — no link segment of either arm within 4 cm of the ray optical-origin → claimed point.

**Latch** (V3.1 (l)): 10 consecutive claims whose FK-lifted **base-frame** points span < 10 mm; the latched point is the window mean. Base-frame, not range, so the camera's own motion cancels.

---

## 4. The stop — (p)

```
stop when:  0.90 ≤ vf_hat ≤ 1.036,  on CLAIM frames only,  held 10 consecutive steps
```

- **denominator**: LIVE (`vf_perenv` recomputed at the claimed point each frame).
- **lower bound 0.90** = the CLEAR threshold.
- **upper bound 1.036** = one quantisation quantum above 1.0. It excludes physically impossible readings — more red pixels than the footprint rule's own count — which the claim gate admits and which the joint hold would otherwise freeze into a latchable false stop (STEP56 §6.1: one env at `vf_hat = 4.98`).
- **gate**: the claim of §3. Counting *every* live frame instead costs false stops 0.028 → 0.178.
- **horizon rule** (when no stop fires): the 10-claim window of smallest base-frame diameter over the drive.

**Hold after the stop**: freeze `q` at the stop and command it (**joint** hold). The task hold is wrong here — it re-aims through a CBF-clamped null space and drifts 109 mm of camera travel over a 345-step hold with every task velocity zero.
**Hysteresis (re-entry)**: leave the hold and drive again iff `vf_hat < 0.80` held 10 steps, **and** no claim window is in progress (`claim_run == 0`), **and** drive budget remains.

---

## 5. The executor contract

**RECOVER emits**: a **2-D tangential unit direction** on the viewing sphere, in the local `(rt, up)` basis, scaled by `A_max = 0.30`. **A radial component `a3` is NOT emitted** — sustained radial breaks the co-primaries at `w_r = 1`, and the plant realises ≤ 0.04 of commanded radial; the burial is the constrained solve's, not the policy's.

**The executor** (OSC) is analytic roll-free pointing on all six left-arm joints in the full 0.9 envelope, **J6 free**:

| | |
|---|---|
| `w_radial` / `w_tangential` | 1.0 / 1.0 (at (1,1) the original two lines run unchanged) |
| `rho` (orientation rows) | 0.3 |
| `lam` (damping) | 0.02 |
| `klim` | 4.0 |
| `QDOT_MAX` | 0.15 rad/s |
| `kp`, `wmax` | 1.0, 0.12 |
| range band guard | barrier on \|r − r0\| ≤ 5 %, `hi` 1.10, `barrier_alpha` 4.0 — a **bound, not a setpoint** |
| joint-bound projection | a commanded component driving a joint within 0.05 rad of its 0.9 bound is projected out (`--wall-aware`) |
| joint-rate CBF | on |

**It returns the executed tangential velocity, and the policy observes executed against commanded.** No trajectory is part of the contract — the circular orbit of STEP47–50 is a diagnostic sweep of the executor, not a template.

**Sequence**: TRACK (v5-S) → RECOVER (this executor) → CLEAR held by the same OSC at A = 0 → latch → freeze. **v5-S is never handed the arm back.**

---

## 6. Measured, at K = 3

Scene: 128 envs × 3 seeds (12345/12346/12347), right arm at **REST** `[−0.7249, 2.4940, −2.3962, 1.0888, 0.7642, −0.2077]`, x4 supersample, 300-step drive, 150-step horizon.

**The stop** (STEP57, AP-3.3):

| false stops | not-trusted | recall after true exit | stops at truly CLEAR | latch med / p90 | latch > 20 mm |
|---|---|---|---|---|---|
| 0.028 (2/72) | 0.030 (1/33) | 0.721 | 0.775 | 2.36 / 4.15 mm | **0.000** |

**The ceiling** (STEP57 §6 + STEP58 A), success at 300 steps on PARTIAL starts, TRUE exit:

| driver | stop | raw | of reachable |
|---|---|---|---|
| planner | privileged | 0.603 | 0.699 |
| planner | **(p)** | 0.542 | 0.628 |
| D4 memory | privileged | 0.562 | 0.652 |
| D4 memory | **(p)** | 0.514 | 0.596 |

"of reachable" divides by 1 − 0.138, (c)'s 14 cm budget residual. **Caveat that must travel with this table: all four rows *drive* on the privileged analytic `visible_fraction`. Only the STOP is deployable.** A policy trained on the deployable observations of §2 is a strictly harder problem than any row here.

**The frozen student under leaves** (STEP45, unchanged by this freeze): `c_hat` is **under-confident** as occlusion rises — claim rate 254/300 at K = 3, 215/300 at K = 6, 154/300 at K = 10.

---

## 7. The adoption decision

`STUDENT_CKPT_RETRAINED` — the STEP46 candidate, "adopted nowhere" per STEP47 — **IS the frozen AP network**, adopted here with this scope:

- **In scope**: the AP path and the AP gate on `dev/hw-mainset`. Every AP number in STEP45–58 was measured on it; without this adoption none of them describes a reproducible system.
- **Out of scope**: `freeze/sim-v1`, which keeps `STUDENT_CKPT` (`phaseC_seed20260902`) and `mask_aware=False`, byte for byte.

## 8. Checking it has not drifted

```bash
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_spec_v1.py        # manifest vs source
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_contract_test.py  # outputs vs reference
```

**FRAGILITY — vf_hat's unbiasedness is a CANCELLATION, not a property.** Measured population-wide,
`k = (n_red / true_vf) / n_fp_hat` = **0.9963** over 918,756 CLEAR+LIVE frames (STEP60), i.e. `vf_hat` is
unbiased. That is **not** because either side is right on its own. It is two ~4.5 % terms cancelling:

* `red_mask_t` (rendered) against `vf_perenv` (analytic) on the AP side, and
* `_red_mask` against `visible_fraction_from_depth` on the label-generator side — measured directly at
  **0.9564 / 0.9545 / 0.9516 / 0.9344** on the unoccluded frames of leaf_k3 / k6 / k10 / sphere
  (STEP60 addendum, `n_target_px / n_analytic_px` in the AP-0 manifests).

**Change either analytic routine — `vf_perenv`, `visible_fraction_from_depth`, or either red mask — and
the cancellation breaks silently**: `vf_hat` acquires a ~4.5 % bias, the stop's 0.90 threshold moves
relative to the truth, and nothing in the running system complains. The contract test below is what
catches it: `n_red`, `n_fp_hat` and `vf_hat` are all pinned per frame, and `red_mask_t`/`vf_perenv` are
hash-pinned by source. Run it after ANY edit to the perception or label geometry, not only after edits
to the spec.

The contract test replays the frozen spec over 1,800 fixed frames (STEP45 K3/K6/K10/sphere + 600 LD-1 pilot) and compares `u`, `v`, `c_hat`, `claim`, `live`, `n_red`, `n_fp_hat`, `vf_hat`. It runs the **deployed** `student_predict(mask_aware=True)` source, exec'd out of the adapter module (which cannot be imported without a live SimulationApp) and **hash-pinned** — so editing the deployed forward pass fails the guard before the net even runs. Tolerance: 1e-5 absolute on floats with NaN patterns exact; counts, gates and all five hashes exact. Measured reproduction: **bit-identical, max |Δ| = 0**.
