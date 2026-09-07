# AP-3 CLOSE-OUT — Stage 1 is a NO-GO. The contribution is the system.

**2026-09-08, `dev/hw-mainset`.** Written from STEP55–61. Read this instead of the seven handoffs if you
have not followed them; each claim below names the step that owns it.

---

## 1. The decision

**Do not train the Stage 1 policy.** Under deployable conditions a learned recovery driver has **no
measurable room** over a 30-line scripted heuristic — at K = 3 *or* K = 6, the only two difficulties
measured. The pre-registered reading for that outcome, written before the K = 6 cells ran, was:

> *scripted recovery is at the ceiling on this executor at both difficulties, and the honest conclusion
> is that the contribution is the SYSTEM — not a learned policy. Say so plainly; do not train to produce
> a result.*

That is the outcome, and this is saying it plainly.

## 2. The evidence, in the order it was produced

**The comparison.** A gradient planner (D5-class information, re-planned every 5 steps) against D4, a
30-step least-squares gradient-ascent heuristic. Success = the TRUE exit (analytic vf ≥ 0.90) within 300
steps, PARTIAL starts only, pooled over 3 seeds, `aggregate_ap3_f.pooled` verbatim, with the budget
residual from the (c) map subtracted. The A/A band was measured, not assumed: **±2 envs on a 72-env pool**
(STEP51 §2.4), √-scaled to **±3 envs on 130**.

| | K = 3 (pool 72–73, band ±2) | K = 6 (pool 130, band ±3) |
|---|---|---|
| planner **privileged** | 0.603 (44) / 0.699 of reachable | 0.562 (73) / 0.670 |
| D4 **privileged** | 0.562 (41) / 0.652 | 0.523 (68) / 0.624 |
| **privileged gap** | **+3 envs — outside** | **+5 envs — outside** |
| planner **deployable** | 0.542 (39) / 0.628 | 0.492 (64) / 0.587 |
| D4 **deployable** | 0.514 (37) / 0.596 | 0.477 (62) / 0.569 |
| **deployable gap** | **−2 envs — on the edge** | **+2 envs — inside** |

**The deployable gap's sign flipped across difficulty while staying inside the band both times.** That is
the signature of noise, not of a small real effect (STEP58, STEP61).

**Better information *is* worth something — the privileged gap is outside the band at both K.** What
erases it is the deployable *stop*: it costs the planner 9 envs and D4 only 6 at K = 6. The better driver
reaches CLEAR more often and so exposes itself to the early-stop failure more often (STEP61 §4).

**Three ways out were checked, and closed:**

1. **Is the residual recoverable?** The stop's cost is **+0.061 raw** of real headroom, and it lives
   entirely in ~5–7 stops that fire early and freeze the arm short of CLEAR. It does *not* live in the
   never-stopped envs: the TRUE exit is a single frame at vf ≥ 0.90, so an env that ever reaches CLEAR is
   already scored a success and a stop that never fires truncates nothing. Of 30 never-stopped envs,
   **26 never reached CLEAR at all** and 4 had already succeeded (STEP59).
2. **Can the footprint model recover it?** No. `k = (n_red/true_vf)/n_fp_hat = 0.9963` over 918,756
   frames, ~1.000 in every bin. It straddles 1.0 *conditionally* — 1.128 where the stop over-reads, 0.899
   where it under-reads — so a constant fixes one by worsening the other. A scalar is also monotone, so
   it cannot change discrimination (AUC 0.9841 invariant); it is only a threshold move, and the full
   sweep meets no bar (T = 0.92 stops in 6 envs of 72; T = 0.94 in 1). **No cells were run** (STEP60).
3. **Does harder occlusion open the gap?** No. K = 6 raises the PARTIAL share 0.190 → 0.339 but leaves the
   start-vf median at 0.647 (from 0.649) and nearest-CLEAR at 5.0 cm. **K = 6 is a bigger population of
   the same problem, not a harder one per env** (STEP61 §1).

**The gate was ruled out as the explanation.** STEP45's claim counts (254 → 215 → 154 of 300) predicted
perception degrading with K; in the loop it does not appear. Stops-at-truly-CLEAR is 0.739/0.775 at K = 6
against 0.786/0.690 at K = 3, truncation rates are comparable, and the stop's cost is roughly constant
(−0.046 to −0.069 raw). A driver that reaches CLEAR gets many claim frames and needs only ten. **So the
absent deployable gap is a driving finding, not a perception one** (STEP61 §4).

## 3. What the contribution actually is

Four things, each measured and each reproducible:

**The executor contract** — V3.1 (o)/(n), committed `c4195b7ae`. RECOVER emits a 2-D tangential unit
direction; the OSC does analytic roll-free pointing on all six joints in the 0.9 envelope, J6 free, range
as a CBF barrier, joint-bound projection, joint-rate CBF, and returns executed-vs-commanded. No trajectory
is part of the contract. v5-S is never handed the arm back.

**The calibrated stop (p)** — `vf_hat ∈ [0.90, 1.036]` on claim frames, held 10, LIVE denominator, joint
hold + hysteresis. Against the STEP55 incumbent: false stops **0.178 → 0.028**, not-trusted
**0.294 → 0.030**, stops-at-truly-CLEAR **0.652 → 0.775**, latch p90 4.15 mm, `> 20 mm` **0**, at a cost
of recall 0.750 → 0.721. The deployable ceiling moved **0.548 → 0.628 of reachable** (STEP56, STEP57).

**The frozen perception spec with a regression guard** — `PERCEPTION_SPEC_V1`, commit `68a7027fb`. The
retrained student adopted for AP with an explicit scope; a manifest generated from source, never
hand-typed; and a contract test that replays the *deployed* forward pass over 1,800 fixed frames and
reproduces eight outputs **bit-identically**, verified to *fail* on three deliberate drifts. It carries
its own fragility note: vf_hat's unbiasedness is a cancellation of two ~4.5 % terms, and breaking either
is silent (commit `feab8c570`).

**The measured ceilings, with their residuals** — the (c) map at both difficulties: within a 300-step
budget a CLEAR viewpoint exists for 0.862 of PARTIAL starts at K = 3 and 0.838 at K = 6; nearest-CLEAR
5.0 cm median, 11.0–11.5 cm p90. Those residuals (0.138, 0.162) are the budget's, not any driver's, and
are subtracted before any row is read.

## 4. The one open thread

**+0.061 raw of stop headroom is real and unclaimed.** It is not reachable through the footprint model
(§2.2) and not through a threshold move (same). It sits in ~5–7 frames per 72 where the *rendered* red
mask disagrees with the *analytic* silhouette under partial occlusion — and no logged observable predicts
which frames those are (k is flat in range, border, occ_n and θ).

Anyone picking this up should note it needs a **different lever**, and that the two obvious ones are
already closed with evidence. It is a new question, not a continuation.

## 5. Limits, stated

* **K = 10 is untested** against this stop and this spec. K = 3 and K = 6 are what is claimed.
* **All four ceiling rows drive on the privileged analytic vf.** "Deployable" in those tables means a
  deployable **stop**, not a deployable driver. A policy trained on the deployable observation fields is a
  strictly harder problem, and its ceiling is *not* any number in this document.
* **ap2 cells are not bit-reproducible** (a student renders in the loop). Every comparison here is
  population-level with a measured A/A band; per-env comparison across rows is not valid.
* Nothing here bears on `freeze/sim-v1`, which is untouched throughout.

## 6. Reproducing any of it

```bash
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_spec_v1.py        # spec vs source
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_contract_test.py  # 1,800-frame guard
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap34_d4.py         # the K=3 four rows
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap37_k6.py         # the K=6 four rows
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap35_residual.py   # where the residual is
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap36_footprint.py  # k's distribution
```

Cells are regenerated by `run_ap3{1,2,3}_*.sh` and `run_ap37_k6.sh`; the maps by `ap3_map.py`.

**Commits:** `c4195b7ae` (executor contract) · `14d932461` (AP-3.0) · `301cd4c6d` (AP-3.1–3.4) ·
`68a7027fb` (spec freeze) · `e89f77d96` (AP-3.5–3.7) · `feab8c570` (spec fragility note).

**A methodological note worth keeping.** Every step here pre-registered its reading before its cells ran,
and three of the seven produced a result the author did not expect: the deployable D4 landing exactly on
the band edge (STEP58), the residual not living where the brief assumed (STEP59), and the footprint model
being right to 0.4 % after it had been named as the fault (STEP60). Two steps ran **no cells at all**
because the offline prediction said there was nothing to buy. That is the discipline paying for itself.
