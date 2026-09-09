#!/usr/bin/env python3
"""STAGE-0 item 11 -- the two START DISTRIBUTIONS side by side, never as a comparison of drivers.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_two_distributions.py DIRECT_CELL... -- HANDOFF_CELL...

`direct` starts are drawn and accepted at the start state; `v5s_handoff` starts are whatever 90 steps of
v5-S produced from the regime home pose. They do NOT share a reset distribution and the point of the
table is the SHIFT, not a winner. Fields: vf, range, c_hat, CLAIM/LIVE, executable fraction, inter-arm
clearance -- and nearest-CLEAR only where the cell recorded it (direct cells do; a handoff cell does not,
because its leaves were planted before the settle moved the camera).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def stats(cells, label):
    vf, rng, chat, claim, live, xfrac, clr, near = [], [], [], [], [], [], [], []
    for c in cells:
        c = Path(c)
        z = np.load(c / "ap2.npz"); a = np.load(c / "adapter.npz"); pe = np.load(c / "per_env.npz")
        i0 = int(z["ctrl_start"])
        vf.append(z["vf"][i0]); rng.append(pe["range_m"][i0])
        chat.append(a["c_hat"][0]); claim.append(a["claim"][0].astype(float)); live.append((a["src"][0] == 0).astype(float))
        clr.append(pe["inter_arm_min"][i0])
        s = c / "start_state.npz"
        if s.exists():
            S = np.load(s); xfrac.append(S["exec_frac"]); near.append(S["nearest_clear_m"])
    g = lambda L: np.concatenate(L) if L else np.array([])
    out = {"label": label, "n": int(g(vf).size), "vf": g(vf), "range_m": g(rng), "c_hat": g(chat),
           "claim": g(claim), "live": g(live), "exec_frac": g(xfrac), "clearance_m": g(clr), "nearest_clear_m": g(near)}
    return out


def main() -> int:
    args = sys.argv[1:]
    if "--" not in args:
        print(__doc__); return 2
    i = args.index("--")
    A = stats(args[:i], "direct"); B = stats(args[i + 1:], "v5s_handoff")
    print("STAGE-0 item 11 -- the two START distributions at take-over (NOT a driver comparison)\n")
    print(f"| field | {'direct  p10/p50/p90':>28} | {'v5s_handoff  p10/p50/p90':>28} |")
    print("|---|---|---|")
    for k in ("vf", "range_m", "c_hat", "exec_frac", "clearance_m", "nearest_clear_m"):
        def f(d):
            v = d[k]
            if v.size == 0: return "not recorded"
            q = np.nanpercentile(v, [10, 50, 90])
            return " / ".join(f"{x:.3f}" for x in q)
        print(f"| {k} | {f(A):>28} | {f(B):>28} |")
    for k in ("claim", "live"):
        print(f"| {k} (fraction at start) | {A[k].mean() if A[k].size else float('nan'):>28.3f} | {B[k].mean() if B[k].size else float('nan'):>28.3f} |")
    print(f"| envs | {A['n']:>28} | {B['n']:>28} |")
    print("\nThe shift is the result. A direct start is drawn to BE a PARTIAL AP problem; a handoff start is\n"
          "whatever the settle left, which is why its vf spreads across regimes and its band is not enforced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
