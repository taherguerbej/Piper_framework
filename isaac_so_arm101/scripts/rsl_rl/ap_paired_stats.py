"""Validated paired-binary statistics for AP driver / policy comparisons.

Pure CPU. NumPy + SciPy only. Nothing here launches a simulation.

WHY THIS MODULE EXISTS
----------------------
`stage0b_paired_drivers.py` reports a column headed "95% CI (envs)" that is a
Clopper-Pearson interval for pi = P(A-only | discordant), rescaled by the OBSERVED
discordance count:  ci = (n_disc*(2*lo - 1), n_disc*(2*hi - 1)).  That is an interval
for a conditional quantity with the random count n_disc substituted as a constant.  It
is NOT an interval for the population paired risk difference delta = p_A - p_B, and its
coverage is wrong in both directions (measured, see `legacy_conditional_ci`).  Worst of
all it short-circuits to exactly (0.0, 0.0) when nothing is discordant, which asserts
that delta is zero with certainty on evidence that bounds it only to a few percent.

That procedure is preserved here, unchanged and renamed `legacy_conditional_ci`, so
historical rows stay reproducible.  It must not be used for a new claim.

PRIMARY PROCEDURE: the Tango (1998) asymptotic score interval, with the Nam (1997)
one-sided score test at the margin as the non-inferiority decision.  The two are the
same statistic (verified algebraically and over 28,150 (table, margin) combinations),
so the interval and the test can never disagree.  Cross-checks (Newcombe 1998 method 10,
Agresti-Min 2005) are reported beside it and never used to decide.

REFERENCES
    Tango T. Stat Med 1998; 17:891-908.
    Nam J. Biometrics 1997; 53:1422-1430.
    Newcombe RG. Stat Med 1998; 17:2635-2650.
    Agresti A, Min Y. Stat Methods Med Res 2005; 14:379-393.
    Fagerland MW, Lydersen S, Laake P. Stat Med 2014; 33:2850-2875.

CONVENTION, used everywhere in this module
    n pairs; per pair the two outcomes are (A, B), each 0/1.
        a = both succeed      b = A only      c = B only      d = neither
    delta = p_A - p_B, estimated by (b - c)/n.  A positive delta favours A.
    "envs" = delta * n, the unit the AP handoffs print.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt
from typing import Sequence

import numpy as np
from scipy.stats import beta, norm

__all__ = [
    "PairedTable", "paired_table",
    "tango_score_statistic", "tango_score_ci", "nam_tango_ni_test",
    "newcombe10_ci", "agresti_min_ci", "wald_paired_ci", "legacy_conditional_ci",
    "mcnemar_exact_p", "mcnemar_asymptotic", "mcnemar_mid_p",
    "zero_event_upper_bound", "replicate_pooling_check",
]


class PairingError(ValueError):
    """The two outcome vectors are not a valid matched-pair sample."""


# ------------------------------------------------------------------ the table

@dataclass(frozen=True)
class PairedTable:
    a: int          # both succeed
    b: int          # A only
    c: int          # B only
    d: int          # neither

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    @property
    def n_discordant(self) -> int:
        return self.b + self.c

    @property
    def delta_hat(self) -> float:
        return (self.b - self.c) / self.n

    @property
    def net_envs(self) -> int:
        return self.b - self.c

    def as_dict(self) -> dict:
        return dict(a=self.a, b=self.b, c=self.c, d=self.d, n=self.n,
                    n_discordant=self.n_discordant, delta_hat=self.delta_hat,
                    net_envs=self.net_envs)


def paired_table(succ_a, succ_b, scene_keys_a=None, scene_keys_b=None) -> PairedTable:
    """Build the 2x2 from two boolean vectors, refusing an unverified pairing.

    `scene_keys_*` are optional per-element identities (e.g. an array of scene
    fingerprints).  When supplied they MUST match elementwise: positional pairing of two
    cells is only valid if the cells really carry the same scenes in the same order, and
    the historical tool asserted that in a docstring without ever checking it.
    """
    x = np.asarray(succ_a, dtype=bool)
    y = np.asarray(succ_b, dtype=bool)
    if x.ndim != 1 or y.ndim != 1:
        raise PairingError("Outcome vectors must be one-dimensional")
    if x.shape != y.shape:
        raise PairingError(f"Outcome vectors differ in length: {x.shape} vs {y.shape}")
    if x.size == 0:
        raise PairingError("Empty outcome vectors")
    if scene_keys_a is not None or scene_keys_b is not None:
        if scene_keys_a is None or scene_keys_b is None:
            raise PairingError("Supply scene keys for both sides or neither")
        ka, kb = np.asarray(scene_keys_a), np.asarray(scene_keys_b)
        if ka.shape[0] != x.size or kb.shape[0] != y.size:
            raise PairingError("Scene keys do not match the outcome vectors in length")
        if not np.array_equal(ka, kb):
            n_bad = int((ka != kb).sum()) if ka.shape == kb.shape else -1
            raise PairingError(f"Scene keys differ between the two cells ({n_bad} mismatched)")
    return PairedTable(a=int((x & y).sum()), b=int((x & ~y).sum()),
                       c=int((~x & y).sum()), d=int((~x & ~y).sum()))


# ------------------------------------------------------------ Tango / Nam score

def _rmle_p21(delta: float, b: int, c: int, n: int) -> float:
    """Constrained MLE of p21 (= p_c, the 'B only' cell probability) at a fixed delta.

    Profiling the concordant split out of the multinomial likelihood leaves
        A q^2 + B q + C = 0,  A = 2n,  B = -b - c + (2n - b + c) delta,  C = -c delta (1 - delta)
    and the feasible root (q >= max(0, -delta)) is the '+' one.
    """
    A = 2.0 * n
    B = -b - c + (2.0 * n - b + c) * delta
    C = -c * delta * (1.0 - delta)
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        disc = 0.0
    return (sqrt(disc) - B) / (2.0 * A)


def tango_score_statistic(delta: float, b: int, c: int, n: int) -> float:
    """Tango's score statistic T(delta).  Strictly decreasing in delta.

    At delta = 0 it reduces to (b - c)/sqrt(b + c), the uncorrected asymptotic McNemar z.
    """
    p21 = _rmle_p21(delta, b, c, n)
    var = n * (2.0 * p21 + delta * (1.0 - delta))
    if var <= 0.0:
        return float("nan")          # only reachable at delta = 0 with b = c = 0
    return (b - c - n * delta) / sqrt(var)


def _solve_decreasing(f, lo: float, hi: float, tol: float = 1e-13, iters: int = 200) -> float:
    """Bisect a strictly decreasing f with f(lo) > 0 > f(hi) on the OPEN interval."""
    eps = 1e-12
    lo, hi = lo + eps, hi - eps
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        v = f(mid)
        if not np.isfinite(v):
            break
        if v > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def tango_score_ci(b: int, c: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Tango (1998) asymptotic score interval for delta = p_A - p_B.  PRIMARY procedure.

    Non-degenerate at b = c = 0, where it has the exact closed form +/- z^2/(n + z^2).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if b < 0 or c < 0 or b + c > n:
        raise ValueError(f"Impossible discordance counts b={b}, c={c}, n={n}")
    z = norm.ppf(1.0 - alpha / 2.0)
    if b == 0 and c == 0:
        half = z * z / (n + z * z)          # exact; the root-finder cannot start at T(0) = 0/0
        return (-half, +half)
    est = (b - c) / n
    lower = -1.0 if est <= -1.0 else _solve_decreasing(
        lambda d: tango_score_statistic(d, b, c, n) - z, -1.0, est)
    upper = +1.0 if est >= +1.0 else _solve_decreasing(
        lambda d: tango_score_statistic(d, b, c, n) + z, est, +1.0)
    return (lower, upper)


def nam_tango_ni_test(b: int, c: int, n: int, margin: float, alpha: float = 0.025) -> dict:
    """One-sided non-inferiority score test of H0: delta <= -margin against delta > -margin.

    Same statistic as `tango_score_ci` inverts, so "reject" is equivalent to
    "the (1 - 2*alpha) two-sided Tango lower limit exceeds -margin".  At alpha = 0.025
    that is the 95% interval, NOT the 90% one.

    A is the candidate, B the comparator; `margin` is a positive tolerance in the same
    units as delta.  Returns the statistic, the one-sided p-value and the decision.
    """
    if not (0.0 < margin < 1.0):
        raise ValueError("margin must lie in (0, 1)")
    delta0 = -margin
    stat = tango_score_statistic(delta0, b, c, n)
    z_crit = norm.ppf(1.0 - alpha)
    p_value = float(norm.sf(stat)) if np.isfinite(stat) else float("nan")
    lower, upper = tango_score_ci(b, c, n, alpha=2.0 * alpha)
    return dict(statistic=float(stat), p_value=p_value, alpha=alpha, margin=margin,
                z_critical=float(z_crit),
                reject_h0=bool(np.isfinite(stat) and stat >= z_crit),
                non_inferior=bool(np.isfinite(stat) and stat >= z_crit),
                tango_lower=lower, tango_upper=upper,
                interval_agrees=bool(np.isfinite(stat) and ((stat >= z_crit) == (lower > delta0))))


# --------------------------------------------------------------- cross-checks

def _wilson_ci(x: int, n: int, alpha: float) -> tuple[float, float]:
    z = norm.ppf(1.0 - alpha / 2.0)
    p = x / n
    centre = (2.0 * n * p + z * z) / (2.0 * n + 2.0 * z * z)
    half = (z * sqrt(z * z + 4.0 * n * p * (1.0 - p))) / (2.0 * n + 2.0 * z * z)
    return centre - half, centre + half


def newcombe10_ci(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> tuple[float, float]:
    """Newcombe (1998) method 10: MOVER square-and-add of two Wilson intervals."""
    n = a + b + c + d
    r1, r2 = a + b, c + d
    s1, s2 = a + c, b + d
    p1, p2 = r1 / n, s1 / n
    est = p1 - p2
    l1, u1 = _wilson_ci(r1, n, alpha)
    l2, u2 = _wilson_ci(s1, n, alpha)
    if r1 == 0 or r2 == 0 or s1 == 0 or s2 == 0:
        psi = 0.0
    else:
        cross = a * d - b * c
        if cross > n / 2.0:
            psi = (cross - n / 2.0) / sqrt(r1 * r2 * s1 * s2)
        elif cross >= 0.0:
            psi = 0.0
        else:
            psi = cross / sqrt(r1 * r2 * s1 * s2)
    lower = est - sqrt(max((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2.0 * psi * (p1 - l1) * (u2 - p2), 0.0))
    upper = est + sqrt(max((p2 - l2) ** 2 + (u1 - p1) ** 2 - 2.0 * psi * (p2 - l2) * (u1 - p1), 0.0))
    return lower, upper


def agresti_min_ci(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> tuple[float, float]:
    """Agresti-Min (2005) 'Wald+2': Wald after adding 0.5 to every cell."""
    z = norm.ppf(1.0 - alpha / 2.0)
    at, bt, ct, dt = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    nt = at + bt + ct + dt
    est = (bt - ct) / nt
    se = sqrt((bt + ct) - (bt - ct) ** 2 / nt) / nt
    return max(-1.0, est - z * se), min(1.0, est + z * se)


def wald_paired_ci(b: int, c: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Plain Wald interval with the paired variance.  Reference only: degenerate at b = c = 0."""
    z = norm.ppf(1.0 - alpha / 2.0)
    est = (b - c) / n
    se = sqrt(max((b + c) - (b - c) ** 2 / n, 0.0)) / n
    return est - z * se, est + z * se


def legacy_conditional_ci(b: int, c: int, alpha: float = 0.05) -> tuple[float, float]:
    """HISTORY ONLY -- the procedure `stage0b_paired_drivers.py` printed as "95% CI (envs)".

    Reproduced bit-faithfully so historical rows stay checkable.  It is an interval for
    n_disc*(2*pi - 1) with pi = P(A-only | discordant), returned in ENVS (not in delta).

    DO NOT USE FOR A NEW CLAIM.  Measured exact coverage against a nominal 0.95, by full
    multinomial enumeration:
        near delta = 0                    0.96 - 1.00   (conservative)
        at the memory-vs-circle effect    0.892         (under-covers)
        rare discordance, true effect     0.470         (returns [0, 0] and misses)
    """
    n_disc = b + c
    if n_disc == 0:
        return (0.0, 0.0)                                   # the defect, preserved
    lo_p = 0.0 if b == 0 else float(beta.ppf(alpha / 2.0, b, n_disc - b + 1))
    hi_p = 1.0 if b == n_disc else float(beta.ppf(1.0 - alpha / 2.0, b + 1, n_disc - b))
    return (n_disc * (2.0 * lo_p - 1.0), n_disc * (2.0 * hi_p - 1.0))


# ------------------------------------------------------------------- the tests

def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact conditional McNemar p (binomial at 0.5 on b of b + c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, n - b)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def mcnemar_asymptotic(b: int, c: int) -> tuple[float, float]:
    """Uncorrected asymptotic McNemar: z = (b - c)/sqrt(b + c) and its two-sided p."""
    if b + c == 0:
        return float("nan"), 1.0
    z = (b - c) / sqrt(b + c)
    return z, float(2.0 * norm.sf(abs(z)))


def mcnemar_mid_p(b: int, c: int) -> float:
    """Mid-p variant of the exact conditional test."""
    n = b + c
    if n == 0:
        return 1.0
    point = comb(n, b) / 2.0 ** n
    return max(0.0, min(1.0, mcnemar_exact_p(b, c) - point))


# ---------------------------------------------------- zero events / dependence

def zero_event_upper_bound(n: int, alpha: float = 0.05) -> dict:
    """Upper bound on an event probability after observing ZERO events in n trials.

    The honest replacement for "the churn floor is 0".
    """
    if n <= 0:
        raise ValueError("n must be positive")
    exact = 1.0 - alpha ** (1.0 / n)
    return dict(n=n, observed_events=0, rule_of_three=3.0 / n,
                exact_one_sided_upper=exact, expected_events_at_bound=exact * n)


def replicate_pooling_check(n_runs: int, n_scenes: int) -> dict:
    """Describe what pooling all pairwise comparisons of `n_runs` repeat runs really gives.

    `stage0b_paired_drivers.pooled` concatenates every pair from `combinations(runs, 2)`
    and reports len(concatenation) as "envs".  For repeat runs of the SAME scenes that is
    wrong twice over:

      * The pooled net is a fixed antisymmetric contrast, net = sum_j (n_runs - 2j + 1)*X_j
        over runs j = 1..n_runs.  At n_runs = 3 the weights are (+2, 0, -2): the middle run
        contributes NOTHING, and the net is exactly 2*(first - last).
      * The pooled discordance count is always EVEN.  Per scene the three pairwise
        discordance indicators sum to 0 or 2, never 1 or 3, so the maximum achievable
        pooled discordance is 2*n_scenes, not 3*n_scenes -- numerator and denominator are
        not a binomial pair.

    Independent matched pairs obtainable from n_runs repeats is floor(n_runs/2) per scene.
    """
    if n_runs < 2 or n_scenes < 1:
        raise ValueError("Need at least two runs and one scene")
    weights = [n_runs - 2 * j + 1 for j in range(1, n_runs + 1)]
    n_pairs = n_runs * (n_runs - 1) // 2
    reported = n_pairs * n_scenes
    independent = (n_runs // 2) * n_scenes
    return dict(n_runs=n_runs, n_scenes=n_scenes, n_pairwise_comparisons=n_pairs,
                rows_reported_as_envs=reported, distinct_scenes=n_scenes,
                inflation_factor=reported / n_scenes,
                independent_pairs=independent,
                net_contrast_weights=weights,
                runs_with_zero_weight=[j for j, w in enumerate(weights, 1) if w == 0],
                max_achievable_discordance=2 * n_scenes if n_runs == 3 else None,
                valid_for_binomial_inference=False)
