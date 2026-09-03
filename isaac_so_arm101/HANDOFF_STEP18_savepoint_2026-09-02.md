# STEP 18 — savepoint: Steps 12-17 committed, and where the work actually stands

**Read this line first:** everything from Steps 12-17 is committed
(**`9386910f6`** + **`033e51f8e`**), the working tree is clean, and generated datasets
now live **outside the repo** at `/mnt/data/datasets/`. The critical path is blocked on
**one decision that is yours**: §4.3's depth route. Nothing downstream of it can be
measured meaningfully until it is settled.

---

## 1. WHAT WAS COMMITTED

| commit | what |
|---|---|
| `113277443` (earlier) | Steps 6-11: the final camera triple, the `HALF_FOV_DEG` split, six sessions of untracked work |
| **`9386910f6`** | **Steps 12-17**: pilot dataset, the roll question closed, overfit smoke Phase A. 26 files, +4,121 |
| **`033e51f8e`** | the anchored `/datasets/` rule at the repo root |

**Verified before committing:** 0 `.npz`, 0 `.pt`, 0 files from `datasets/`, `tmp/` or
`AIOS/`. Working tree clean afterwards.

### A gitignore rule that was silently too broad

`p3_results/p4_*`, added to hide the dataset symlink, was **also swallowing all three
analyser scripts** (`p4_pilot_analyse.py`, `p4_pilot_spotcheck.py`, `p4_smoke_overlay.py`)
and the entire smoke results directory. Caught by checking `git check-ignore` per path
rather than trusting the pattern. Narrowed to the symlink plus `*.pt` checkpoints;
the JSONs, spot-check PNGs and every script are now tracked.

**Worth generalising:** a `*` in a gitignore path is how work disappears quietly. Check
`git check-ignore` on the things you *expect* to be tracked, not only on the things you
mean to hide.

---

## 2. WHERE THE DATA LIVES

| | path |
|---|---|
| datasets (real) | `/mnt/data/datasets/p4/pilot_5k/` — 72 MB, with its own `README.md` |
| repo alias | `isaac_so_arm101/p3_results/p4_pilot_5k` (symlink; both resolve) |
| disk | `nvme1n1p2`, 938 G, **794 G free**. `/` is 95 % full and nothing may be written there |

Measured **14.4 KB/frame**, so a 150 k main set is **~2.2 GB**. The repo root **is**
`/mnt/data`, so `datasets/` is outside `isaac_so_arm101/` but inside the repo root — it is
kept out of git by an anchored rule, not by location. There is no other filesystem with
space. Also cleared this session: `/tmp/IsaacLab/usd_*`, 13 per-launch directories on the
tight disk, which nothing cleans up.

---

## 3. THE STATE OF THE WORK, HONESTLY

### Settled and verified

* **Camera triple** — 52.640 deg / 224x126 / `core_percentile`, applied, re-verified
  bit-identically twice (Steps 11, 13), `v5-S` and `v5-R` config trees diff to ZERO.
* **`v5-S`'s gate** — 1.0379 PASS, reproduced **three times** to four decimals.
* **The roll question** — closed by measurement. Unconstrained sampling is correct;
  the `roll30` variant is the off-distribution one. Mechanism understood (null direction
  in the reward).
* **The pilot** — 5,000 frames, 7/7 gates inside pre-registered bands, zero leakage.
* **Phase A of the smoke** — the label -> network -> loss chain is sound; head (a)
  reaches 0.08 mm on 64 frames, three orders under the 20 mm budget.

### Blocked on ONE decision, and it is yours

> **§4.3's depth route: a single bilinear tap (frozen) vs `core_percentile` (adopted
> everywhere else).** They differ by **3.8x** (4.097 vs 1.087 mm) on the pilot frames,
> and the 2 mm Phase A bar sits **below** what the frozen route can reach — so head (b)
> failed against a bar its own spec cannot meet.

Until this is settled, **the head-to-head is not measurable** and Phase B is not worth
running. Swapping the route would very likely make head (b) pass; that is a frozen-spec
change and was deliberately not made.

### Open, not blocking

* **§4.4 term scaling** — `L_heat` is 97.5 % of the loss at the plateau; Huber is
  quadratic in metres so a 4 mm error contributes ~1e-5. Will matter at main-set scale.
* **Multi-env batching** — 0.660 s/frame means 150 k = **27.5 h** single-env. A
  prerequisite for the main set, not an optimisation.
* **The two missing dataset sources** — teacher rollouts and scripted sweeps (40 % of the
  contract's main set) have **no generators**. This is the largest unbuilt piece.
* **Seed variance** — head (a)'s best-in-budget spanned 0.081-1.069 mm across three
  launches at fixed seeds (cuDNN nondeterminism). Any head-to-head must average seeds.
* **O6** — real ZED depth noise, the one place `core_percentile` could lose to
  `core_median`. Needs hardware.
* **The 5.8 % `fx` defect is CLOSED** (Step 10) — hand-eye is no longer gated on it.

---

## 4. A PATTERN WORTH NAMING

Across Steps 9-17 the same failure shape has now appeared **eight times**: a value that
does not follow its source, failing silently rather than loudly.

| | |
|---|---|
| `render_sphere_view(image_size=)` hardcoded, ignores `K` | Step 9 |
| `p3gen.IMG_H` read from the sampler's own module scope | Step 9 |
| `labels.make_label(width=, height=)` defaulting to the pinned size — **went live**, mislabelled 62 frames | Step 9 |
| `baseline_estimate.recover_point_cam(method=)` shadowing `depth_reduce`'s default | Step 11 |
| `POINTING_CONE_HALF_DEG` renamed out of the contract's threshold scanner | Step 11 |
| lazy-npz decompression, 470x slowdown | Step 17 |
| missing `__main__` guard overwriting a checkpoint | Step 17 |
| `p3_results/p4_*` swallowing the analysers | here |

Three were caught by a **deliberate cross-check that no test existed for** — the
`vf >= 1.0 AND in_frustum == False` cross-tab, comparing checkpoint timestamps, and
`git check-ignore` per expected path. **The lesson is not "add more tests"; it is that
these are found by asking "what should this equal, independently?" and computing both
sides.** Two suggestions from earlier steps remain unimplemented and would each have
caught one: the `vf`/`in_frustum` assertion, and a per-launch unique artefact directory
(not just a unique log path — the collision has now happened three times).

---

## 5. NEXT

1. **Decide §4.3's depth route.** Everything in the perception line waits on it.
2. Re-run Phase A for head (b) under that decision; if it passes, Phase B for both,
   seed-averaged.
3. Multi-env batching, then the two missing dataset sources, before any 150 k commit.
4. O6 when hardware is available.
