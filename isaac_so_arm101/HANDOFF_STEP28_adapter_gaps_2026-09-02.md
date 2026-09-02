# STEP 28 — the three pre-adapter gaps: **A clean, B clean (the "optimistic end" caveat closes), C finds NO existing signal**

Read-only on the policy. No retraining, no head change, no adapter. **Wall-clock ~6 min**
(A+B 4.3 min for 6 evals, reproducibility check ~1.5 min, C 9.1 s).

Standing rule adopted here and onward: **`tight<15 deg` is co-primary with the gate ratio**
for every perception-side decision (STEP27 §5.2 — the gate is a ratio and is blind to
hold-frame degradation). Non-overlap on either metric is a degradation claim; 3 seeds.

Decision recorded and used as the comparator throughout: **HOLD = camera-frame freeze, fired
only on out-of-frustum** (V7c-cam). No `T_base_cam`, no §6.1 deviation. World-frame hold plus
a hand-eye sweep is the recorded upgrade path, deferred.

---

## 0. THE COMPARATOR IS UNMOVED — checked, because it nearly was not

Adding the AR(1) path required two new latent tensors seeded from the injector's own
generator. Seeding them unconditionally **shifts the noise stream of every i.i.d. variant**,
which would have silently invalidated STEP27's V7c-cam as a comparator — the exact
"value silently not matching its source" shape this project has been bitten by repeatedly.
The draw is now gated behind `correlated=True`, and the gating is verified rather than
asserted: re-running `V7ccam` under the new code gives

    ratio 1.040693 · in_view 0.807981 · tight 0.374335

**bit-identical** to `V7cCAM_seed12345` from STEP27. A and B are therefore one-axis against an
unmoved baseline. Both specs were dumped from their result JSON to confirm exactly one field
differs from the comparator (`prior_offset` 0->120 for A; `correlated` False->True for B).

## 1. A — V6-redo: the outage moved INSIDE the measured window

`prior_steps=30` at `prior_offset=120` (= `SETTLE_STEPS` + 30). Inside the window the
estimator is treated as having **no memory**, so it emits the workspace-centre PRIOR bearing
and prior range — a genuine cold start, not a hold. (Without forcing that, `acquired` is
already true at step 120 and the variant would have measured a hold, which is not the
question.)

| variant | n | gate ratio min/mean/max | tight<15 min/mean/max | avail | verdict |
|---|---|---|---|---|---|
| baseline privileged | 3 | 1.0376/1.0403/1.0453 | 0.3750/0.3845/0.3931 | 1.000 | reference |
| **V7c-cam (comparator)** | 3 | 1.0254/1.0316/1.0407 | 0.3743/0.3814/0.3859 | 0.736 | comparator |
| **A — outage at step 120** | 3 | 1.0272/1.0315/1.0371 | 0.3745/0.3821/0.3868 | 0.730 | **no degradation, both co-primary** |

Ratio max 1.0371 and tight max 0.3868 both overlap the comparator's [1.0254, ...] and
[0.3743, ...]. **No cold-start cost is detectable.**

### 1.1 BUT THE TEST IS UNDERPOWERED, and by a stated amount

The outage is 30 steps of the 960 measured, **3.12%**. If the searcher were *completely*
untracked for the whole outage and recovered instantly afterwards, the largest possible drop
in `tight<15` is `0.0312 x 0.3814 = 0.0119`. The comparator's own 3-seed spread is
`0.3859 - 0.3743 = 0.0116`. **The maximum detectable effect is the same size as the seed
noise.** So A rules out a cold-start cost with a long recovery tail, but it CANNOT distinguish
"no cost" from "a total one-second loss followed by instant recovery". Reporting it as "clean"
without this number would overstate it.

Closing that properly needs the metric restricted to the outage-plus-recovery window, which
is a new instrument, not a variant — out of scope here.

## 2. B — temporally correlated noise. **The STEP27 caveat closes.**

STEP27 flagged its i.i.d. draw as "the optimistic end". B replaces it with an AR(1) process at
the same marginals. **Exact process**, `_advance_ar1`:

    phi  = exp(-1 / tau),  tau = 5 policy steps        ->  phi = 0.81873
    x_t  = phi x_{t-1} + sqrt(1 - phi^2) e_t                e_t ~ N(0, 1)      magnitude
    r_t  = phi r_{t-1} + sqrt(1 - phi^2) n_t                n_t ~ N(0, I_3)    axis

`x_t` and `r_t` are stationary standard normal, so `mu + sd x_t` in LOG space leaves the
magnitude **exactly** LogNormal(mu, sd) and `r_t` exactly isotropic. The marginals are the
ones STEP27 used; only the time structure changes. Lag-1 autocorrelation of the log-magnitude
is 0.8187, error decaying to 1/e over 5 steps (167 ms at 30 Hz).

| variant | n | gate ratio min/mean/max | tight<15 min/mean/max | applied err | verdict |
|---|---|---|---|---|---|
| V7c-cam (comparator, i.i.d.) | 3 | 1.0254/1.0316/1.0407 | 0.3743/0.3814/0.3859 | 8.04 deg | comparator |
| **B — AR(1), tau = 5** | 3 | 1.0313/1.0368/1.0403 | 0.3693/0.3763/0.3815 | 7.94 deg | **no degradation, both co-primary** |

Ratio overlaps (1.0403 vs floor 1.0254). Tight max 0.3815 vs comparator floor 0.3743 —
overlaps. Applied error is matched (7.94 vs 8.04 deg), confirming the marginals held.

**STEP27 §2's "optimistic end" caveat is closed at tau = 5 steps.** Correlation on the
~170 ms scale costs nothing measurable. Not closed for much longer correlation times; tau was
pinned at 5 and only 5 was run.

## 3. C — in-frustum separability from existing outputs. **NO EXISTING SIGNAL.**

Population as specified and verified: HIDDEN n=1316 = **715 in-frustum / 601 out**. CLEAR
(3,004) and PARTIAL (680) are 100% in-frustum — confirmed, since `classify_regime` routes
anything out-of-frustum to HIDDEN — so they carry no within-population contrast and serve only
as the negative control. Three Phase C checkpoints, no training, 9.1 s.

AUROC is reported **orientation-free** (`max(a, 1-a)`), so a signal separating in either
direction counts; the column is the worst seed.

| signal | AUROC per seed (in-frustum positive) | oriented, worst seed | control: C+P vs out-of-frustum | verdict |
|---|---|---|---|---|
| `c_hat` | 0.9278 / 0.9626 / **0.6869** | **0.6869** | 0.9999 / 1.0000 / 0.9999 | below bar |
| `heat_peak` | 0.8976 / 0.6262 / 0.5231 | 0.5231 | 0.9943 / 0.9903 / 0.7961 | below bar |
| `heat_entropy` | 0.0919 / 0.4862 / 0.5636 | 0.5138 | 0.9998 / 0.9999 / 0.9968 | below bar |
| `kp_edge_dist_px` | 0.3688 / 0.7088 / 0.7530 | 0.6312 | 0.7744 / 0.5116 / 0.6825 | below bar |

**BEST: `c_hat`, oriented AUROC 0.6869 across seeds, against a 0.95 bar.**
**RECOMMENDATION: no existing signal.** Stopping here as instructed — adding an `in_frustum`
output to `head_sc` adds parameters and is a recorded change for you to decide.

### 3.1 WHY it fails, which matters for whatever you decide next

The means say it plainly (seed 20260901):

| signal | HIDDEN in-frustum | HIDDEN out-of-frustum | CLEAR+PARTIAL |
|---|---|---|---|
| `c_hat` | 0.0012 | 0.0001 | 0.9089 |
| `heat_peak` | 0.1084 | 0.0268 | 0.4081 |
| `heat_entropy` | 5.8185 | 6.8162 | 1.7901 |

**`c_hat` answers "can I see the target", not "is the target in the frustum".** It is a
near-perfect detector of the wrong question — the control separates CLEAR+PARTIAL from
out-of-frustum at **0.9999-1.0000** — but a fully-occluded in-frustum target and an absent
one look the same to the network, because in both cases no target pixel exists. 0.0012 vs
0.0001 is not a usable margin, and its per-seed AUROC swings 0.93 / 0.96 / 0.69, so it is not
even stably wrong.

`heat_entropy` is worth one note: it INVERTS between seeds (0.0919 then 0.5636), i.e. two
checkpoints disagree about which way the signal points. That rules it out as a mechanism, not
just as a score.

### 3.2 The consequence the decision should weigh

The adopted config needs to distinguish **HIDDEN-in-frustum (emit a bearing — OC-1 measured
2.9 deg there, and STEP27's V3 showed the searcher tolerates it) from out-of-frustum (hold)**.
That is exactly the 715-vs-601 contrast no existing signal resolves.

A `c_hat >= T` rule would instead treat all 715 HIDDEN-in-frustum frames as unavailable and
hold through them, dropping availability from ~0.74 toward the CLEAR+PARTIAL fraction. **That
is a different operating point and it was NOT measured** — it is one variant if you want it,
but it is not what STEP27's V7c-cam result licenses.

## 4. ARTEFACTS

- `scripts/rsl_rl/v5s_student_noise.py` — `prior_offset`, AR(1) (`_advance_ar1`), variants
  `V7ccam` / `V6r` / `V8`.
- `scripts/vision/p4_frustum_separability.py` — C, and `p3_results/p4_smoke_p2/frustum_separability.json`.
- `p3_results/v5s_noise/{V6r,V8}_seed*`, `_verify_V7ccam_repro`, `phase3.log`.

Nothing retrained, no head changed, no adapter written, hand-eye sweep not run.
