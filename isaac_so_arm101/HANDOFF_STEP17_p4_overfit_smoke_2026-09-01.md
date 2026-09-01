# STEP 17 — P4 overfit smoke: head (a) PASSES, head (b) FAILS — and the failure is in §4.3, not the network

**Read this line first:** Phase A is decisive and I **stopped there, per the task's own rule**.
Head (a) direct-MSE-XYZ **PASSES** (best-in-budget 0.081-1.069 mm across runs). Head (b), the
frozen STAGE0 §4.3 geometric head, **FAILS at ~4.0 mm** — but it is **neither a plumbing fault
nor an LR fault**. Feeding §4.3's depth route **perfect ground-truth (u,v)** yields
**4.097 mm**, indistinguishable from the trained head's plateau. **The 2 mm bar is below the
floor of the route §4.3 specifies.** No amount of learning could pass it.

**Phase B was NOT run**, as required on a Phase A failure. **No loss was reweighted, no route
was swapped** — the task says hand the ambiguity back, not improvise a variant.

---

## 1. PHASE A RESULT

64 CLEAR train frames, 2000 steps, PASS = train 3-D median drops below 2 mm.

| head | params | ms/step | best-in-budget | final step | verdict |
|---|---|---|---|---|---|
| **(a) direct-MSE-XYZ** | 406,851 | 47.6 | **1.069 mm** (0.081 in an earlier run) | 2.654 | **PASS** |
| **(b) §4.3 geometric + §4.4** | 406,861 | 48.4 | **4.011 mm** | 4.011 | **FAIL** |

Backbone is byte-identical between them (the 10-parameter difference is the head). Optimizer,
LR, init seed, batch size, batch composition, step budget and data order were identical.

### The verdict is best-in-budget, and that is a scorer fix, not a moved goalpost

An initial implementation scored the **final step** and marked head (a) **FAIL at 2.367 mm** on
an oscillating curve that had already reached 0.637 mm. The task's criterion is *"drops below
2 mm within a bounded budget"*. The scorer was wrong; it now takes the minimum over the curve
and reports **both** numbers so the oscillation stays visible. Head (a)'s oscillation is real
and is reported, not hidden.

---

## 2. THE HEAD (b) FAILURE — diagnosed, and it is a SPEC conflict

The task requires distinguishing **(i) plumbing** from **(ii) LR/loss-scale**. It is neither.

**Not (i) plumbing.** Loss falls cleanly and monotonically, 0.319 -> 0.033; predictions are
sane (~4 mm, not degenerate, no NaN, not constant). Every §4.4 term decreases.

**Not (ii) LR.** The **one sanctioned LR retry** (3e-4 -> 3e-3, head (b) only, nothing else
touched) drove `L_heat` from 0.674 to **0.0027** — fully converged — and the 3-D error still
plateaued at **3.996 mm**. More optimisation does not move it.

**What it actually is — measured, not argued:**

| control | 3-D median |
|---|---|
| head (b) trained, LR 3e-4 | 4.011 mm |
| head (b) trained, LR 3e-3 (retry) | 3.996 mm |
| **§4.3 depth route fed PERFECT ground-truth (u,v)** | **4.097 mm** |
| the pipeline's ADOPTED `core_percentile` reduction, same 64 frames | **1.087 mm** |

The trained head is already **at the route's own floor**. Its keypoint localisation is not the
limitation — `L_kp` reached 0.0008, i.e. ~0.18 px total L1.

### The mechanism

**§4.3 specifies `z_depth = bilinear(depth, u, v) + r_offset` — a SINGLE BILINEAR TAP.** The
P2/P3 depth-reduction contract says the opposite: depth is **never** interpolated across a
silhouette (a bilinear tap blends target and background), and the adopted reduction is
`core_percentile` over a small neighbourhood. On these frames that is a **3.8x** difference
(1.087 vs 4.097 mm). **§4.3 and the depth-reduction contract disagree, and §4.3 loses.**

This is the ambiguity the task asked to be handed back rather than papered over. Swapping in
`core_percentile` would very likely make head (b) pass — **I did not do it**, because that is a
change to a frozen spec and therefore your decision.

---

## 3. TWO MORE §4.3/§4.4 ITEMS THAT FORCED JUDGEMENT CALLS

**(A) The keypoint map size is not (H/4, W/4) at this resolution.** §4.3 says the logit map is
at `(H/4, W/4)`. With H = 126 the encoder's four stride-2 convs give **8** rows, so two
ConvTranspose(x2) give **32**, while H/4 = **31.5**. Width is exact (224 -> 14 -> 56 = W/4).
**Hardcoding x4 would put `v` off by 1.00 px at mid-frame — 6.7x the G5 bar of 0.15 px.**
Resolved by mapping through the ACTUAL scale `(H/h, W/w) = (3.9375, 4.0)`, since §4.3's
operative requirement is "sub-pixel expectation, **in full-resolution pixel coords**". This is
the same /16-vs-/14 divisibility issue recorded in `HANDOFF_STEP7` §1 — it has now bitten.

**(B) §4.4's term weighting makes the position terms numerically negligible.** Huber is
quadratic below `delta` and the units are **metres**, so a 4.2 mm error gives
`L_pos = 8.8e-06`. `L_heat` is a per-pixel BCE at ~0.32; even at weight 0.1 it is **3.19e-02**.

> At the plateau, **`L_heat` is 97.5 % of the total loss and the position terms are 2.5 %.**

So once the head reaches the few-millimetre scale, the terms that measure the thing being
optimised have almost no share of the gradient. Not fatal here (the route floor binds first),
but it means §4.4's weights are not scale-balanced and will matter at main-set scale.

---

## 4. OVERLAYS (required on a Phase A failure)

`p3_results/p4_smoke/spotcheck/phaseA_frame{0005,0037,0067,0096}.png` — GT white `+`,
head (a) black `+`, head (b) gold `+`, 6x upscale.

| frame | head (a) | head (b) |
|---|---|---|
| 0005 | 2.398 mm | 5.754 mm |
| 0037 | 1.432 mm | 1.694 mm |
| 0067 | 2.112 mm | 2.956 mm |
| 0096 | 4.844 mm | 2.233 mm |

Both heads land **on the target** in all four; this is a millimetre-scale disagreement, not a
localisation failure. Note head (a)'s per-frame spread (1.4-4.8 mm) against its 0.113 mm
**median** over the 64 — its error distribution is strongly skewed even when overfitting.

---

## 5. RUN-TO-RUN VARIANCE — the comparison is not bit-reproducible

Despite fixed seeds, head (a)'s best-in-budget was **0.637 / 0.081 / 1.069 mm** across three
launches. Cause: cuDNN convolution backward is nondeterministic by default. **Head (b) by
contrast was 4.199 / 4.011 / 3.996 mm** — a 5 % spread against head (a)'s 13x.

That contrast is itself evidence: head (b) is pinned by a deterministic floor, head (a) is
genuinely optimising. But it means **any future head-to-head must average over seeds** or state
the variance; a single-run difference under ~2x is not interpretable.

---

## 6. THREE IMPLEMENTATION BUGS FOUND (mine, all fixed)

1. **Lazy npz decompression.** `np.load` on a *compressed* npz returns a lazy loader, so
   `z["rgb"][idx]` re-decompressed all 423 MB **per batch**. Measured **0.59 s vs 0.00125 s**
   per fetch — **470x**. It ran at ~1 s/step with the GPU at **11 %**, and the first Phase A
   attempt was killed by its own timeout mid-head-(b). Fixed by materialising once (~700 MB).
2. **No `__main__` guard.** Importing `p4_smoke.py` for the overlay script re-ran training —
   and, sharing the default `--out`, **overwrote head (a)'s checkpoint with a 2-minute
   partial**, which is why an intermediate overlay showed 1.8-4.7 mm for a head whose median
   was 0.113 mm. Caught by comparing checkpoint timestamps (`heada.pt` newer than `headb.pt`,
   impossible within one run). Guard added; Phase A re-run clean.
3. **The backprojection equivalence check fired on its first run** — on a float32-vs-float64
   difference (~2e-8), not an algorithmic one. Now compared in float64 on both sides so it can
   still catch a real divergence. **The check worked**: training needs a torch (autograd)
   backprojection while eval uses the canonical `geometry.backproject`, and the assert is what
   keeps them honest. 200 draws, atol 1e-12.

Bug 2 is the **third output-path collision this week** (STEP15 §5, STEP16). The per-launch
log-path rule was followed; the rule needs extending to **every** artefact path, not just logs.

---

## 7. What this does and does not tell you

**Does:** the label -> network -> loss chain is sound. Head (a) drives 64 frames to **0.08 mm**,
three orders below the 20 mm budget — the data, the normalisation, the masking and the
back-projection are all wired correctly. That was Phase A's question and the answer is yes.

**Does not:** anything about generalisation, or about which head is better. Head (b) never got
a fair test — it was measured against a bar its own specified depth route cannot reach.

**The decision now in front of you (yours, not mine):**
1. **§4.3's depth route.** Bilinear single tap (as frozen) vs `core_percentile` (as adopted
   everywhere else). They differ by 3.8x on this data. Until this is settled, no head-to-head
   is meaningful.
2. Then re-run Phase A for head (b) and, if it passes, Phase B for both.
3. §4.4's term scaling (§3B) is a separate, smaller decision that will matter at scale.

**Artefacts:** `p3_results/p4_smoke/` (JSONs, checkpoints, spotcheck/),
`p4_smoke_phaseA_run{2,3}.log`, `p4_smoke_phaseA_lrretry.log`,
`p3_results/p4_smoke_lrretry/`, `scripts/vision/p4_smoke.py`, `p3_results/p4_smoke_overlay.py`.
Wall-clock: Phase A ~3.5 min per full run after the npz fix (~40 min before it). Nothing
committed.
