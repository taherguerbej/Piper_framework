#!/usr/bin/env python3
"""STEP52 §1: the A/A bit-identity check on the executor edit (the STEP51 method — every array of a
reference cell, and every JSON scalar).

    env -u PYTHONPATH .venv/bin/python scripts/rsl_rl/ap3_bitid.py \\
        p3_results/ap1c/wall_j6free_A0.30_seed12345 p3_results/ap3/bitid/aa_setpoint0_seed12345

With `--report` the cells are expected to DIFFER (the K_R > 0 cell) and the difference is quantified
instead of failed: per array, the max absolute difference and where it first appears.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SKIP_JSON = {"wall_clock_s", "range_setpoint", "outdir"}
NPZ = ("per_env.npz", "wall_exec.npz", "ap2.npz", "adapter.npz", "barrier_diag.npz")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--report", action="store_true", help="quantify the difference instead of requiring identity")
    args = ap.parse_args()
    bad, seen = [], 0
    for name in NPZ:
        a, b = args.ref / name, args.new / name
        if not a.exists() or not b.exists():
            if a.exists() != b.exists():
                bad.append(f"{name}: present in only one cell ({'ref' if a.exists() else 'new'})")
            continue
        za, zb = np.load(a), np.load(b)
        ka, kb = set(za.files), set(zb.files)
        for k in sorted(ka & kb):
            seen += 1
            xa, xb = za[k], zb[k]
            if xa.shape != xb.shape:
                bad.append(f"{name}:{k} shape {xa.shape} vs {xb.shape}")
                continue
            if xa.dtype.kind in "SU" or xb.dtype.kind in "SU":
                if not np.array_equal(xa, xb):
                    bad.append(f"{name}:{k} differs (text)")
                continue
            if not np.array_equal(xa, xb):
                d = np.abs(xa.astype(np.float64) - xb.astype(np.float64))
                idx = np.unravel_index(np.nanargmax(d), d.shape)
                bad.append(f"{name}:{k} max|d| {np.nanmax(d):.3e} at {idx}, "
                           f"{float((d > 0).mean()):.4f} of elements differ")
        for k in sorted(ka ^ kb):
            bad.append(f"{name}:{k} present in only one cell")
    ja = json.loads((args.ref / "ap1_osc.json").read_text())
    jb = json.loads((args.new / "ap1_osc.json").read_text())
    for k in sorted(set(ja) & set(jb) - SKIP_JSON):
        if ja[k] != jb[k]:
            bad.append(f"json:{k} {ja[k]!r} vs {jb[k]!r}")
        seen += 1
    verdict = "DIFFERENCES (expected, --report)" if args.report else ("IDENTICAL" if not bad else "NOT IDENTICAL")
    print(f"[A/A] {args.ref.name} vs {args.new.name}: {seen} arrays/scalars compared -> {verdict}")
    for line in bad[:80]:
        print(f"   {line}")
    if len(bad) > 80:
        print(f"   ... and {len(bad) - 80} more")
    if not bad:
        print("   every array and every compared scalar is equal element for element")
    return 0 if (args.report or not bad) else 1


if __name__ == "__main__":
    raise SystemExit(main())
