# STEP71 — the statistical instrument repaired: a validated paired interval, the A/A control corrected, and `1536*d` replaced

**2026-09-10, `dev/hw-mainset`, HEAD `ebc642330`.** Executes item 2 of the remaining sequence in
HANDOFF_STEP68 ("repair the statistical tool"), against the requirements in
`AP_NI_MARGIN_MEMO_first_stop_v1_2026-09-10.md` §"Requirements for the next task".

**CPU only.** No Isaac, renderer, CUDA, hardware, dataset generation, student training or PPO was
launched. The frozen contract, the scorer, the controllers, the drivers, the student and every
historical aggregator were left untouched. **Nothing committed** (three new files, §7).

Scope note: this is the STATISTICAL half of STEP68 item 2. The observation-contract half —
non-claim `vf_hat`, the `exec_over_cmd` rename, online/offline observation equivalence, frame
stacking — is **not started** and is not covered here. §8.

---

## 0. The verdict in one table

| requirement (memo) | answer | where |
|---|---|---|
| validated paired risk-difference interval/test | **built**: Tango (1998) score interval + Nam (1997) one-sided NI test, validated against 10 published targets; 29/29 tests pass | §2, §3 |
| retain the defective interval as `legacy_conditional_ci` | **done** — reproduces every published row to the printed digit | §1.3, §3 |
| zero discordance is not zero uncertainty | **quantified**: the A/A row's true 95% interval is **[−2.914, +2.914] pp**, not `[0, 0]` | §4 |
| handle A/A dependence | **done**: the pooled row is 128 scenes counted 3×, the middle run has **exactly zero weight**, and pooled discordance can only be even | §4.2 |
| distinguish training / evaluation / render replicates | **taxonomy written**; the study currently varies only two of the three, and **zero** independently trained networks exist | §6 |
| remove `1536*d` as a decision rule | **removed and replaced**: it understates the required sample by **2.05–2.93×**, and by **4.4×** when fed the retired endpoint's discordance | §5 |

**The one number that changes a decision.** On the frozen primary endpoint, with all 384 matched
scenes, oracle−D4 is −2.083 pp with a Tango 95% interval of **[−6.208, +1.981] pp**. The lower limit
lies **below the −5 pp candidate margin**, so non-inferiority at 5 pp is *not* demonstrated
(one-sided p = 0.080). The already-spent 384-pair budget has **power 0.673** at that margin.

---

## 1. What was wrong

### 1.1 The interval was for the wrong parameter

`stage0b_paired_drivers.py:74-76` (and the duplicate at `:100-102`) computes a Clopper-Pearson
interval for `pi = P(A-only | discordant)` and rescales it by the **observed** discordance count:
`ci = (n_disc*(2*lo - 1), n_disc*(2*hi - 1))`. That is an interval for a conditional quantity with
the random count `n_disc` substituted as a known constant. All uncertainty about how often the two
drivers disagree at all is discarded. Structurally it can never leave `[-n_disc, +n_disc]`.

### 1.2 Its coverage is wrong in BOTH directions

Measured, by exact multinomial enumeration (agent) and by 20,000-draw Monte Carlo (independently, me)
— the two agree to ~0.001:

| regime | legacy coverage (nominal 0.95) |
|---|---|
| near δ = 0 (the oracle-vs-D4 row) | 0.96 – 1.00 — **conservative** |
| at the memory-vs-circle effect size | **0.892** — under-covers |
| rare discordance with a true effect | **0.470** — returns `[0, 0]` and misses |
| 60-config sweep at n = 128 | min **0.382**, mean 0.798, 57 % of configs below 0.94 |

**This does not overturn STEP65's conclusion.** In the regime that row sat in, the legacy interval was
*too wide*, so "oracle − memory is directional but its CI includes zero" survives the repair — the
corrected interval `[−6.208, +1.981]` pp still includes zero. What the defect did damage is the
**positive-control** row and anything that reads a lower limit against a margin.

### 1.3 It also scored a retired endpoint

`succ()` at `:28` uses `(true_exit_step >= 0) & (<= 300)` over the whole recorded window — "ever
reached true CLEAR", which `first_stop_v1` explicitly retired (later CLEAR cannot rescue a false
stop). The operative discordance on the frozen endpoint is **62/384 = 0.1615**; the retired one gives
**30/384 = 0.0781**. Every sample-size statement derived from the old tool's `d` was computed on an
endpoint that no longer decides anything, and understates the real discordance by **2.07×**.

### 1.4 One concern checked and CLEARED

The scipy-free fallback `_beta_ppf` (`:33-52`, a trapezoid + bisection) is **accurate to ~1e-7**
against `scipy.stats.beta.ppf` on six representative quantiles. It is not a defect. Recorded so it is
not re-litigated.

## 2. The replacement

`scripts/rsl_rl/ap_paired_stats.py` — pure CPU, numpy + scipy.

**Primary**: the Tango (1998) asymptotic score interval for δ = p_A − p_B, inverted by bisection on
the strictly decreasing score statistic
`T(δ) = (b − c − nδ) / sqrt(n(2·q̃(δ) + δ(1−δ)))`, with the constrained MLE `q̃` the feasible root of
`2n q² + [−b − c + (2n − b + c)δ] q − cδ(1−δ) = 0`.

**Decision**: the Nam (1997) one-sided score test at the margin — the *same* statistic, so the
interval and the test can never disagree. Verified on **>1,000** (table, margin) combinations in the
test suite; the agent verified the identity algebraically and over 28,150 combinations.

Why Tango and not the others:
1. It is **non-degenerate at b = c = 0**, with the exact closed form **±z²/(n + z²)** — and this
   project has exactly such a table.
2. It was the only candidate never below 0.94 coverage in a 60-configuration sweep at n = 128
   (min 0.9453) — matching Fagerland, Lydersen & Laake (2014), who recommend it after evaluating 24
   methods.
3. Interval and test are one decision by construction.

**Cross-checks, reported beside it and never used to decide**: Newcombe (1998) method 10 (MOVER of
two Wilson intervals), Agresti–Min (2005) Wald+2, plain paired Wald.

**Preserved**: `legacy_conditional_ci`, bit-faithful, with its measured coverage in the docstring and
a "DO NOT USE FOR A NEW CLAIM" banner.

**Two new guards.** `paired_table` refuses to pair two cells unless per-scene fingerprints match
elementwise — the old tool paired positionally and asserted scene identity *in a docstring it never
checked*. `replicate_pooling_check` describes what pooling repeat runs actually yields (§4.2).

## 3. Validation — 29/29, against published numbers only

```
cd /mnt/data/isaac_so_arm101
env -u PYTHONPATH .venv/bin/python -m unittest discover -s scripts/rsl_rl -p test_ap_paired_stats.py -v
```

Nothing is validated against this module's own output. Targets:

| source | table | checked |
|---|---|---|
| `contingencytables` (R) `test-ch8.R`, Cavo 2012 | a=59 b=6 c=16 d=80 | Tango `[−0.1240, −0.0054]`, Newcombe10, Agresti–Min, Wald, McNemar asymptotic/exact/mid-p — all to 4–6 dp |
| Newcombe 1998 **Table III**, zero-discordance family (f=g=0, n=54) | six (e,h) splits | method 10 limits to 4 dp; Tango invariant at ±0.066414 |
| `contingencytables` degenerate tables | (0,3,0,0) and (0,0,3,0) | boundary pinning at δ̂ = ±1 |
| `contingencytables` (1,0,0,1) | n = 2 | zero-discordance Newcombe `[−0.5734, +0.5734]` — **not** `[0,0]` |
| Agresti, *Intro to CDA* 2e Table 8.1 | n = 1144 | Wald `[−0.004603, +0.048309]`, McNemar z = 1.6171, p = 0.105853 |
| Fagerland et al. 2014 Table V / `ratesci::pairbinci` | Bentur 2009 | Tango/Newcombe/Wald to 3 dp — **source reached us via an aggregator, flagged in the test** |
| this project's own published rows | b=22 c=15; b=53 c=11 | `legacy_conditional_ci` reproduces `[−5.8, +18.7]` and `[+27.3, +52.6]` envs |

Plus behavioural tests: the b=c=0 closed form to 13 dp; `T(0)` ≡ the McNemar z; strict monotonicity on
a 4,001-point grid; interval contains the estimate on 300 random tables; the interval excludes 0
exactly when McNemar's asymptotic test rejects (400 tables); NI test ≡ interval on >1,000 cases; the
pairing guards; and the two dependence identities on 2,000 random tables.

## 4. The A/A control, corrected

### 4.1 What the three cells are

`memory_seed12345`, `aa_memory_seed12345_rep1`, `aa_memory_seed12345_rep2` — same driver, same **128**
scenes (`start_state.npz` byte-identical), three separate process launches. They are **real repeats,
not copies**: 20 of 32 `ap2.npz` arrays differ, 23 of 23 in `adapter.npz`. `p_cam` differs by up to
38 mm, `vf` by up to 0.033.

**But `true_exit_step` is bit-identical across all three**, which is the array the old success metric
was computed from. The zero discordance was a property of that one array, not of the pipeline.

**And the three runs are not exchangeable**: `rep1` and `rep2` have **bit-identical** post-action
`vf` (max|Δ| = 0.0 over all 360×128 entries) while `base` differs from both. Two of the three
"independent" repeats are not independent of each other. Verified directly.

### 4.2 Why the pooled row is not a sample of 384

Two exact algebraic identities, both verified on random tables:

1. **The pooled net discards the middle run.** Over runs `1..R` the tool's concatenation gives
   `net = Σ_j (R − 2j + 1)·X_j`. At R = 3 the weights are **(+2, 0, −2)**: the reported number is
   exactly `2·(base − rep2)` and **`rep1` contributes nothing**.
2. **Pooled discordance is always even.** Per scene the three pairwise indicators sum to 0 or 2, never
   1 or 3. Maximum achievable discordance is **256**, not 384 — numerator and denominator are not a
   binomial pair.

Distinct scenes: **128**. Independent matched pairs: **128**, not 384. The reported "envs 384" is a
**3.00× inflation**, printed in the same column as two cross-driver rows where 384 *is* honest (the
three seeds are verified disjoint, 384/384 distinct `target_root`).

### 4.3 The corrected churn floor

| quantity | value |
|---|---|
| observed discordance, each pair | 0 of 128 (both endpoints) |
| old tool | `[0, 0]` envs, p = 1.0 → "the churn floor is 0" |
| exact one-sided 95 % upper bound on the per-scene flip probability | **2.313 %** = 2.96 scenes of 128 |
| Tango 95 % interval for the A/A risk difference | **[−2.914, +2.914] pp = [−3.73, +3.73] envs** |

**The A/A band is the same size as the effects being measured.** oracle−D4 is −2.083 pp — *inside*
the band. That comparison is not resolvable at this budget even in principle.

### 4.4 Zero flips is luck, not stability — and it is measurable

The churn reaches the terminating decision without crossing the bar:

* **4 of 128** A/A envs change their first-stop step; env 94 moves by **154 steps** (292 → 138).
* Of 85 envs stopping in all three runs, only 2 churn in the scored quantity (max |Δvf@stop| 0.0115)
  — but **14 of 85 (16.5 %)** sit closer to the 0.90 boundary than that largest observed churn.
* On the k1_mixed pool, **24 of D4's 230 stops are within 0.01** of the boundary, 48 within 0.02.
* Timing fragility (agent, on 635 stoppers): a ±1-step shift of the first stop would flip
  CORRECT/FALSE on **18 episodes (1.6 %)**, ±2 steps on 37 (3.2 %).

### 4.5 And there is no A/A control for the pool the primary numbers come from

The repeats exist only on `stage0/k1_direct`. The primary endpoint is reported on
`stage0b/k1_mixed`, whose sampler differs (STEP65 item B added wall-adjacent strata). **No replicate
band has been measured on the pool that decides anything.**

## 5. `1536*d` — provenance, why it goes, and what replaces it

**Provenance**, reproduced exactly. Conditional on `m = b + c`, `b ~ Bin(m, π)` and `b − c = 2b − m`,
so `Var(b−c) = 4mπ(1−π)`. Setting **π = ½ — i.e. assuming the true effect is exactly zero** — gives
half-width `1.96·sqrt(d·N)` envs. Requiring that below the margin, **with the interval assumed centred
at zero** so that "half-width < M" is read as "excludes −M", gives `N > 1.96²·d/M² = 1536.64·d` at
M = 0.05.

Both assumptions are the ones an NI study may not make: it is a **precision statement evaluated at the
null**, not a power statement, and it conflates a narrow interval with a rejected test. Escalating on
the *realised* `d` compounds it with a data-dependent stopping rule that has no coverage justification.

**The replacement**: power of the actual decision procedure (`nam_tango_ni_test`), simulated at
α = 0.025 one-sided, `d = 0.1615` (the operative discordance on the frozen endpoint), 20,000 draws
per point, vectorised statistic validated against the scalar test function to < 1e-9.

| margin | power | required pairs | seeds of 128 | `1536*d` says | understatement |
|---:|---:|---:|---:|---:|---:|
| 3 pp | 0.80 | 1,412 | 11.0 | 689 | **2.05×** |
| 3 pp | 0.90 | 1,905 | 14.9 | 689 | **2.76×** |
| 5 pp | 0.80 | **523** | 4.1 | 248 | **2.11×** |
| 5 pp | 0.90 | 695 | 5.4 | 248 | **2.80×** |
| 10 pp | 0.80 | 138 | 1.1 | 62 | **2.22×** |
| 10 pp | 0.90 | 182 | 1.4 | 62 | **2.93×** |

Planned at a non-null alternative (candidate truly 1 pp worse), M = 5 pp, power 0.80: **815 pairs**.

**What the spent budget bought**: at 384 pairs, power is **0.298** (M = 3 pp), **0.673** (M = 5 pp),
0.998 (M = 10 pp). The 5 pp comparison was underpowered before it ran.

**Compounded error.** Feeding the retired endpoint's `d = 0.0781` into `1536*d` gives **120 pairs**
against a correct **523** — a **4.4× understatement**.

No margin, power target or budget is adopted here. These are the numbers a prospective choice needs.

## 6. Replicate taxonomy

| source of variation | what varying it licenses | does this study vary it? |
|---|---|---|
| independently trained networks | generalisation over training runs — the only thing that supports "a learned policy beats D4" | **NO. Zero trained policies exist.** `--driver` has always been scripted |
| evaluation scene samples | generalisation over scenes | **yes** — the 3 "seeds" are scene draws (12345/12346/12347), verified disjoint |
| repeated renders of identical scenes | the measurement floor | **partially** — 3 runs, 1 pool, and 2 of the 3 are not independent of each other (§4.1) |

**Consequence.** Every "3 seeds" statement in the AP record is 3 evaluation scene samples. When a
policy exists, more scenes will not substitute for more training seeds, and the current A/A band
measures render churn only — it contains no training-seed component at all.

## 7. Files

New, uncommitted:
* `scripts/rsl_rl/ap_paired_stats.py` — the module (Tango, Nam NI, Newcombe10, Agresti–Min, Wald,
  `legacy_conditional_ci`, McNemar variants, `zero_event_upper_bound`, `replicate_pooling_check`,
  `paired_table` with fingerprint guards).
* `scripts/rsl_rl/test_ap_paired_stats.py` — 29 tests, published targets only.
* `scripts/rsl_rl/report_ap_paired_stats.py` — the replacement for `stage0b_paired_drivers.py`.

Unmodified on purpose: `stage0b_paired_drivers.py`, `aggregate_stage0_k1.py`,
`ap_episode_first_stop_v1.py`, `rescore_ap_first_stop_v1.py`, the frozen contract and every cell.

```
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/report_ap_paired_stats.py
```

### Corrected headline rows (first_stop_v1 correct-stop@300, 384 distinct matched scenes)

| pair | net | diff | **Tango 95 % (primary)** | legacy said | exact p |
|---|---:|---:|---|---|---:|
| memory vs circle | +29 | +7.552 pp | **[+3.686, +11.658] pp** | [+13.33, +41.73] envs | 0.00026 |
| oracle vs memory | −8 | −2.083 pp | **[−6.208, +1.981] pp** | [−23.57, +8.36] envs | 0.374 |
| oracle vs circle | +21 | +5.469 pp | **[+0.952, +10.080] pp** | [+2.67, +37.70] envs | 0.024 |

## 8. Not done

* **The observation-contract half of STEP68 item 2**: non-claim `vf_hat` semantics, the
  `exec_over_cmd` rename, online/offline observation equivalence, frame stacking before recurrence.
  Not started.
* No margin, power target or evaluation budget adopted — §5 supplies the numbers, not the decision.
* No A/A control exists on `k1_mixed` (§4.5); measuring one needs repeat runs, i.e. GPU time.
* `stage0b_paired_drivers.py` is left in place. It should be marked superseded rather than deleted,
  since it is the only way to regenerate the historical rows exactly.

## 9. Retractions and corrections recorded

* **STEP65 §A "the churn floor on per-env success is 0" — REFUTED.** The correct statement is
  ≤ 2.313 % per scene (95 %), interval [−2.914, +2.914] pp. Carried into `STAGE1_PROMPT` as "an A/A
  churn floor of ZERO discordant pairs"; that sentence needs amending.
* **`stage0b_paired_drivers.py` docstring, "1 env on 128 across batches" — REFUTED as a floor.** It is
  a difference of marginal counts, which bounds discordance only from below; the second-batch cells
  are no longer on disk.
* **STEP64's +9 envs vs the +7 the arrays now give.** The adjudicated statistic moved by 2 envs
  between two same-config batches — the same order as the effect it was measuring.
* **Mine, earlier in this session**: I first described the legacy defect as simply "reports zero
  uncertainty". That is one of three failure modes and not the most consequential; the interval also
  under-covers at 0.892 where the effect is real. Corrected in §1.2.
* **Cleared, not a defect**: the scipy-free `_beta_ppf` fallback (§1.4).
