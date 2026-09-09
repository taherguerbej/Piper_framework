#!/usr/bin/env python3
"""STAGE-0b item C -- FALSE-STOP (bucket B) attribution, OFFLINE, from saved cells only.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0b_false_stops.py ROOT [ROOT2 ...]

A bucket-B episode is one where (p) fired on an aligned true vf < 0.90. The stop is TERMINAL and the
joint hold freezes the arm, so the saved cells contain no post-stop trajectory: this script does NOT
ask whether the env would have reached CLEAR later, which would need a stop-disabled replay (out of
scope). It reports only what the pre-stop record supports.

Everything stop-related is scored at the ALIGNED index [k-1] (STEP61 section 2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def cell_rows(cell: Path):
    j = json.loads((cell / "ap1_osc.json").read_text()); z = np.load(cell / "ap2.npz"); a = np.load(cell / "adapter.npz")
    i0 = int(z["ctrl_start"]); vf = z["vf"][i0:]                       # (T+1, N) from the start state
    ex, tex = z["exit_step"], z["true_exit_step"]
    sv = z["start_vf"]; driver = j["ap2"]["driver"]
    rows = []
    for n in np.nonzero(ex >= 0)[0]:
        k = int(ex[n]); ka = min(max(k - 1, 0), vf.shape[0] - 1)
        vfa = float(vf[ka, n])
        if vfa >= 0.90:
            continue                                                   # bucket A
        pre = vf[:ka + 1, n]
        near = int((pre >= 0.80).sum())                                # frames spent near CLEAR before firing
        w = slice(max(ka - 9, 0), ka + 1)                              # the 10-frame hold window that armed the stop
        def g(key, default=np.nan):
            return a[key][w, n] if key in a.files else np.full(10, default)
        vh = g("vf_hat"); nred = g("n_red"); nfp = g("n_fp_hat"); ch = g("c_hat")
        rows.append(dict(
            driver=driver, cell=cell.name, env=int(n), k=k,
            reached_clear_before=bool(0 <= tex[n] <= k),
            max_vf_before=float(pre.max()), vf_at_fire=vfa, below=0.90 - vfa,
            frames_near_clear=near, start_vf=float(sv[n]),
            vf_hat_window=float(np.nanmedian(vh)), bias=float(np.nanmedian(vh)) - vfa,
            n_red=float(np.nanmedian(nred)), n_fp_hat=float(np.nanmedian(nfp)), c_hat=float(np.nanmedian(ch))))
    return rows, int((ex >= 0).sum()), len(ex)


def main() -> int:
    roots = [Path(r) for r in sys.argv[1:]]
    allrows = []; tot_stop = 0; tot_env = 0
    import collections as _c
    env_by_driver = _c.Counter()
    for R in roots:
        for c in sorted(p for p in R.iterdir() if (p / "ap2.npz").exists()):
            r, ns, ne = cell_rows(c); allrows += r; tot_stop += ns; tot_env += ne
            env_by_driver[json.loads((c / 'ap1_osc.json').read_text())['ap2']['driver']] += ne
    if not allrows:
        print("no bucket-B episodes found"); return 0
    import collections
    by = collections.defaultdict(list)
    for r in allrows:
        by[r["driver"]].append(r)
    print(f"STAGE-0b item C -- bucket B (FALSE STOP), {len(allrows)} episodes over {tot_env} envs "
          f"({len(allrows)/tot_env:.3f}); stops of any kind {tot_stop}")
    print("\n| driver | B episodes | rate | reached CLEAR before firing | max vf before (med) | vf at fire (med) | "
          "below 0.90 (med) | frames >=0.80 before (med) | vf_hat - true vf at the window (med) | n_red (med) | "
          "n_fp_hat (med) | c_hat (med) | start vf (med) | time-to-fire (med) |")
    print("|" + "---|" * 14)
    for d, rows in sorted(by.items()):
        m = lambda k: np.median([r[k] for r in rows])
        print(f"| {d} | {len(rows)} | {len(rows)/env_by_driver[d]:.3f} | "
              f"{sum(r['reached_clear_before'] for r in rows)}/{len(rows)} | {m('max_vf_before'):.3f} | "
              f"{m('vf_at_fire'):.3f} | {m('below'):.3f} | {m('frames_near_clear'):.0f} | {m('bias'):+.3f} | "
              f"{m('n_red'):.0f} | {m('n_fp_hat'):.0f} | {m('c_hat'):.3f} | {m('start_vf'):.3f} | {m('k'):.0f} |")
    v = np.array([r["vf_at_fire"] for r in allrows]); b = np.array([r["bias"] for r in allrows])
    sv = np.array([r["start_vf"] for r in allrows]); nb = np.array([r["below"] for r in allrows])
    print(f"\npooled: vf at fire p10/p50/p90 {np.percentile(v,10):.3f} / {np.percentile(v,50):.3f} / {np.percentile(v,90):.3f}")
    print(f"        distance below 0.90   p10/p50/p90 {np.percentile(nb,10):.3f} / {np.percentile(nb,50):.3f} / {np.percentile(nb,90):.3f}")
    print(f"        vf_hat - true vf      p10/p50/p90 {np.nanpercentile(b,10):+.3f} / {np.nanpercentile(b,50):+.3f} / {np.nanpercentile(b,90):+.3f}")
    print(f"        share firing within 0.05 of CLEAR: {(nb <= 0.05).mean():.3f}   within 0.10: {(nb <= 0.10).mean():.3f}")
    print(f"        already reached true CLEAR before firing: {np.mean([r['reached_clear_before'] for r in allrows]):.3f}")
    print("\nstart-vf bin of the false-stop episodes (the ray distribution's own shape):")
    for lo, hi in ((0.20, 0.35), (0.35, 0.50), (0.50, 0.70), (0.70, 0.90)):
        m = (sv >= lo) & (sv < hi)
        print(f"  [{lo:.2f}, {hi:.2f}): {int(m.sum()):4d} episodes   vf at fire med {np.median(v[m]) if m.any() else float('nan'):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
