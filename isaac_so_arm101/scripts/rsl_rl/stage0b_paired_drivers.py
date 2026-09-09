#!/usr/bin/env python3
"""STAGE-0b item A -- the PAIRED per-scene driver comparison, with its same-driver A/A control.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0b_paired_drivers.py [ROOT]

Two cells at the same seed see the SAME scenes (verified: start_vf, left_q and nearest_clear are
array-identical across drivers), so success@300 can be compared env by env. The 2x2 discordance table
is (both / A-only / B-only / neither); the paired effect is b - c ENVS, tested exactly (McNemar's exact
= a binomial test on b of b+c at p = 0.5) with a Clopper-Pearson interval carried back into envs.

WHY THE CONTROL IS REQUIRED. These cells are not bit-reproducible: the renderer varies across
processes, the student's claims follow, and a stop can fire a step or two differently (STEP64 section 2).
So SAME-driver repeats already produce discordant pairs. A cross-driver discordance means nothing until
it is read against that churn, which is what the A/A rows measure.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2] / "p3_results/stage0/k1_direct"
HORIZON = 300


def succ(cell: Path, h=HORIZON) -> np.ndarray:
    z = np.load(cell / "ap2.npz"); t = z["true_exit_step"]
    return (t >= 0) & (t <= h)


def _beta_ppf(q, a, b):
    try:
        from scipy.stats import beta
        return float(beta.ppf(q, a, b))
    except Exception:                                  # bisection on the regularised incomplete beta
        from math import lgamma, exp
        def cdf(x):
            if x <= 0: return 0.0
            if x >= 1: return 1.0
            lc = lgamma(a + b) - lgamma(a) - lgamma(b)
            n, s, term = 4000, 0.0, 0.0
            for i in range(n):                          # simple trapezoid on the density
                xi = (i + 0.5) * x / n
                s += exp(lc + (a - 1) * np.log(xi) + (b - 1) * np.log(1 - xi)) * (x / n)
            return min(max(s, 0.0), 1.0)
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if cdf(mid) < q: lo = mid
            else: hi = mid
        return (lo + hi) / 2


def exact_binom_p(b, n):
    """Two-sided exact binomial p at p0 = 0.5 (McNemar's exact)."""
    if n == 0:
        return 1.0
    from math import comb
    k = min(b, n - b)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def table(A: Path, B: Path, label: str):
    sa, sb = succ(A), succ(B)
    both = int((sa & sb).sum()); a_only = int((sa & ~sb).sum())
    b_only = int((~sa & sb).sum()); neither = int((~sa & ~sb).sum())
    n_disc = a_only + b_only
    diff = a_only - b_only
    p = exact_binom_p(a_only, n_disc)
    if n_disc:
        lo_p = 0.0 if a_only == 0 else _beta_ppf(0.025, a_only, n_disc - a_only + 1)
        hi_p = 1.0 if a_only == n_disc else _beta_ppf(0.975, a_only + 1, n_disc - a_only)
        ci = (n_disc * (2 * lo_p - 1), n_disc * (2 * hi_p - 1))
    else:
        ci = (0.0, 0.0)
    return dict(label=label, n=len(sa), both=both, a_only=a_only, b_only=b_only, neither=neither,
                n_disc=n_disc, diff=diff, p=p, ci=ci)


def show(rows, title):
    print(f"\n{title}")
    print(f"| pair | envs | both | A-only | B-only | neither | discordant | A-B (envs) | 95% CI (envs) | exact p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['label']} | {r['n']} | {r['both']} | {r['a_only']} | {r['b_only']} | {r['neither']} | "
              f"{r['n_disc']} | **{r['diff']:+d}** | [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['p']:.4f} |")


def pooled(pairs, label):
    sa = np.concatenate([succ(a) for a, _ in pairs]); sb = np.concatenate([succ(b) for _, b in pairs])
    class P:  # a tiny shim so `table` can be reused on the concatenation
        pass
    both = int((sa & sb).sum()); a_only = int((sa & ~sb).sum()); b_only = int((~sa & sb).sum())
    neither = int((~sa & ~sb).sum()); n_disc = a_only + b_only
    p = exact_binom_p(a_only, n_disc)
    if n_disc:
        lo_p = 0.0 if a_only == 0 else _beta_ppf(0.025, a_only, n_disc - a_only + 1)
        hi_p = 1.0 if a_only == n_disc else _beta_ppf(0.975, a_only + 1, n_disc - a_only)
        ci = (n_disc * (2 * lo_p - 1), n_disc * (2 * hi_p - 1))
    else:
        ci = (0.0, 0.0)
    return dict(label=label, n=len(sa), both=both, a_only=a_only, b_only=b_only, neither=neither,
                n_disc=n_disc, diff=a_only - b_only, p=p, ci=ci)


def main() -> int:
    R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DEFAULT
    seeds = (12345, 12346, 12347)
    print(f"STAGE-0b item A -- paired per-scene success@{HORIZON}, {R}")

    rows = [table(R / f"oracle_seed{s}", R / f"memory_seed{s}", f"oracle vs memory, seed {s}") for s in seeds]
    rows.append(pooled([(R / f"oracle_seed{s}", R / f"memory_seed{s}") for s in seeds], "**oracle vs memory, POOLED**"))
    show(rows, "CROSS-DRIVER: A = oracle, B = memory")

    rows = [table(R / f"memory_seed{s}", R / f"circle_seed{s}", f"memory vs circle, seed {s}") for s in seeds]
    rows.append(pooled([(R / f"memory_seed{s}", R / f"circle_seed{s}") for s in seeds], "**memory vs circle, POOLED**"))
    show(rows, "POSITIVE CONTROL: A = memory, B = circle (the method must find this clearly)")

    aa = [x for x in (R / "memory_seed12345", R / "aa_memory_seed12345_rep1", R / "aa_memory_seed12345_rep2")
          if (x / "ap2.npz").exists()]
    if len(aa) < 2:
        print("\n(no A/A repeat cells in this root -- the churn floor is the one measured on the STEP64 root: "
              "0 discordant pairs within a batch, 1 env on 128 across batches)")
        return 0
    rows = [table(x, y, f"A/A {x.name.replace('memory_seed12345','base').replace('aa_','')} vs "
                        f"{y.name.replace('memory_seed12345','base').replace('aa_','')}")
            for x, y in combinations(aa, 2)]
    rows.append(pooled(list(combinations(aa, 2)), "**A/A control, POOLED (3 pairs)**"))
    show(rows, "A/A CONTROL: same driver, same scenes, independent renders -- this is the churn floor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
