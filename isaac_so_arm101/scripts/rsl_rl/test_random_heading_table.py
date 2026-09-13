#!/usr/bin/env python3
"""A5 CPU test -- ap1_common.random_heading_table (the random-direction driver's angle table).

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_random_heading_table.py

Asserts: deterministic (two calls bit-equal); per-env streams independent -- one pair |rho| <= 4/sqrt(T) (0.211 at
T = 360), mean over 300 pairs |rho_bar| <= 3/sqrt(T*n_pairs), max |rho| <= 5/sqrt(T) (measured false-alarm rate of the
whole test on truly independent uniforms: 0.2 %), all T*N values distinct, and lag cross-correlation between env 0
and env i shifted by i steps <= 5/sqrt(T) (catches a shared stream read at different offsets, which the plain
correlation bars cannot); uniform on [0, 2pi) (pooled KS < 0.02, per-env KS p90 < 0.10); paired by (seed, env)
(a different seed changes every column; more envs or more rows leave existing entries unchanged); (cos, sin) unit.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from ap1_common import RANDOM_DRIVER_TAG, random_heading_table  # noqa: E402


def ks_uniform(x):
    x = np.sort(np.asarray(x, dtype=np.float64) / (2 * math.pi)); n = x.size
    return float(max(np.max(np.arange(1, n + 1) / n - x), np.max(x - np.arange(0, n) / n)))


def main() -> int:
    N, T, seed = 128, 360, 12345
    A = random_heading_table(seed, N, T); B = random_heading_table(seed, N, T)
    fails = []
    if A.shape != (T, N) or A.dtype != np.float64:
        fails.append(f"shape/dtype {A.shape} {A.dtype}")
    if not np.array_equal(A, B):
        fails.append("not deterministic")
    if np.array_equal(A[:, 0], A[:, 1]):
        fails.append("env 0 and env 1 share a stream")
    # independence: with T samples the sampling SD of a correlation is ~1/sqrt(T) (0.053 at T = 360), so the bar is
    # 4 SD on one pair and a near-zero MEAN over many pairs -- a fixed |rho| < 0.05 would fail on pure noise.
    rho = np.corrcoef(A[:, 0], A[:, 1])[0, 1]
    if abs(rho) > 4.0 / math.sqrt(T):
        fails.append(f"env 0/1 correlation {rho:.3f} > 4/sqrt(T) = {4.0 / math.sqrt(T):.3f}")
    pairs = np.random.default_rng(0).integers(0, N, (300, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    rhos = np.array([np.corrcoef(A[:, i], A[:, j])[0, 1] for i, j in pairs])
    if abs(rhos.mean()) > 3.0 / math.sqrt(T * len(rhos)) or np.abs(rhos).max() > 5.0 / math.sqrt(T):
        fails.append(f"pairwise correlations mean {rhos.mean():+.4f}, max |rho| {np.abs(rhos).max():.3f}")
    if np.unique(A).size != A.size:
        fails.append(f"only {np.unique(A).size} distinct values of {A.size} (streams share values)")
    for lag in (1, 2, 3):
        c = np.corrcoef(A[lag:, 0], A[:-lag, lag])[0, 1]
        if abs(c) > 5.0 / math.sqrt(T - lag):
            fails.append(f"lag-{lag} cross-correlation env0/env{lag} {c:+.3f} (shared shifted stream?)")
    ks_all = ks_uniform(A.ravel())
    if ks_all > 0.02:
        fails.append(f"pooled KS {ks_all:.4f} > 0.02")
    ks_env = np.array([ks_uniform(A[:, i]) for i in range(N)])
    if np.percentile(ks_env, 90) > 0.10:
        fails.append(f"per-env KS p90 {np.percentile(ks_env, 90):.3f} > 0.10")
    if not ((A >= 0) & (A < 2 * math.pi)).all():
        fails.append("angles outside [0, 2pi)")
    C = random_heading_table(seed + 1, N, T)
    if (np.isclose(A, C).all(axis=0)).any():
        fails.append("a different seed left some env column unchanged")
    D = random_heading_table(seed, N + 64, T)
    if not np.array_equal(A, D[:, :N]):
        fails.append("adding envs changed existing env columns (pairing by (seed, env) broken)")
    E = random_heading_table(seed, N, T + 100)
    if not np.array_equal(A, E[:T]):
        fails.append("a longer T changed the first T rows (stream is not a prefix)")
    dirs = np.stack([np.cos(A), np.sin(A)], -1)
    if np.abs(np.linalg.norm(dirs, axis=-1) - 1).max() > 1e-12:
        fails.append("emitted directions are not unit")
    print(f"random_heading_table(seed={seed}, N={N}, T={T}, tag={RANDOM_DRIVER_TAG}): pooled KS {ks_all:.4f}, "
          f"per-env KS p50/p90 {np.median(ks_env):.3f}/{np.percentile(ks_env, 90):.3f}, rho(0,1) {rho:+.3f}, pairwise mean {rhos.mean():+.4f} max|rho| {np.abs(rhos).max():.3f}")
    if fails:
        print("  FAIL"); [print(f"    {f}") for f in fails]; return 1
    print("  PASS"); return 0


if __name__ == "__main__":
    sys.exit(main())
