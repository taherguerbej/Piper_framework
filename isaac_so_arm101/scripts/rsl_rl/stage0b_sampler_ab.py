#!/usr/bin/env python3
"""STAGE-0b item B -- the SAMPLER A/B: STEP64's unstratified pool vs the mixed-terrain pool.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0b_sampler_ab.py OLD_ROOT NEW_ROOT

ONE axis: the sampler. Same drivers, same seeds, same everything else. The scenes are NOT matched
across the two roots (a different sampler draws different scenes by definition), so this is a
population comparison, not the paired one item A uses -- the between-seed spread is the yardstick.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STALL_CMD, STALL_EXEC, STALL_N = 0.020, 0.002, 20


def cell(c: Path):
    j = json.loads((c / "ap1_osc.json").read_text()); z = np.load(c / "ap2.npz")
    D = int(j["ap2"]["drive_steps"]); t = z["true_exit_step"]; N = t.size
    vc, ve, amp = z["v_cmd"][:D], z["v_exec"][:D], z["amp"][:D]
    bad = (vc > STALL_CMD) & (ve < STALL_EXEC) & (amp > 0)
    stall = np.zeros(N, bool)
    for n in range(N):
        r = 0
        for k in range(D):
            r = r + 1 if bad[k, n] else 0
            if r >= STALL_N: stall[n] = True; break
    ex = z["exit_step"]; vf = z["vf"][int(z["ctrl_start"]):]
    vfa = np.array([vf[min(max(ex[n] - 1, 0), vf.shape[0] - 1), n] if ex[n] >= 0 else np.nan for n in range(N)])
    s = np.load(c / "start_state.npz")
    return dict(n=N, s150=int(((t >= 0) & (t <= 150)).sum()), s300=int(((t >= 0) & (t <= D)).sum()),
                stall=int(stall.sum()), B=int(((ex >= 0) & (vfa < 0.90)).sum()), A=int(((ex >= 0) & (vfa >= 0.90)).sum()),
                ttc=t[t >= 0].astype(float), xf=s["exec_frac"], acc=j["start_state"]["acceptance_per_draw"],
                reasons=j["start_state"]["reasons"])


def side(root: Path, label: str):
    print(f"\n### {label}  ({root})")
    print("| driver | envs | succ@150 | succ@300 | t-CLEAR med/p90 | A | B false stop | STALL | exec_frac p10/p50/p90 | acceptance/draw |")
    print("|" + "---|" * 10)
    out = {}
    for d in ("circle", "memory", "oracle"):
        cs = [cell(root / f"{d}_seed{s}") for s in (12345, 12346, 12347) if (root / f"{d}_seed{s}" / "ap2.npz").exists()]
        if not cs: continue
        n = sum(c["n"] for c in cs); f = lambda k: sum(c[k] for c in cs)
        ttc = np.concatenate([c["ttc"] for c in cs]); xf = np.concatenate([c["xf"] for c in cs])
        out[d] = dict(n=n, s300=f("s300"), s150=f("s150"), per_seed=[c["s300"] for c in cs], stall=f("stall"))
        print(f"| {d} | {n} | {f('s150')/n:.3f} | {f('s300')/n:.3f} | {np.median(ttc):.0f} / {np.percentile(ttc,90):.0f} | "
              f"{f('A')} | {f('B')} ({f('B')/n:.3f}) | **{f('stall')}** | "
              f"{np.percentile(xf,10):.2f} / {np.percentile(xf,50):.2f} / {np.percentile(xf,90):.2f} | "
              f"{np.mean([c['acc'] for c in cs]):.3f} |")
    return out


def main() -> int:
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    a = side(old, "A: STEP64 unstratified pool"); b = side(new, "B: mixed-terrain pool (0.15 / 0.15 / 0.70)")
    print("\n### the one axis, succ@300 (population, not paired -- read against the per-seed spread)")
    print("| driver | old | new | delta (envs) | old per-seed | new per-seed |")
    print("|---|---|---|---|---|---|")
    for d in ("circle", "memory", "oracle"):
        if d in a and d in b:
            print(f"| {d} | {a[d]['s300']/a[d]['n']:.3f} ({a[d]['s300']}) | {b[d]['s300']/b[d]['n']:.3f} ({b[d]['s300']}) | "
                  f"{b[d]['s300']-a[d]['s300']:+d} | {a[d]['per_seed']} | {b[d]['per_seed']} |")
    ordering = lambda x: [k for k in sorted(x, key=lambda d: -x[d]["s300"])]
    print(f"\nordering old: {' > '.join(ordering(a))}   new: {' > '.join(ordering(b))}")
    print(f"STALL total: old {sum(v['stall'] for v in a.values())}   new {sum(v['stall'] for v in b.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
