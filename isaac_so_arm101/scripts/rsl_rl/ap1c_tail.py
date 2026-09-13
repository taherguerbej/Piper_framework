"""AP-1c tail analysis (CPU, per_env.npz only): is the tight miss a take-over transient or a steady
tail, and where in the orbit the range leaves the barrier band. Usage: ap1c_tail.py DIR [DIR ...]"""
import sys, json
from pathlib import Path
import numpy as np

for d in sys.argv[1:]:
    z = np.load(Path(d) / "per_env.npz"); i0 = int(z["ctrl_start"]); TH = z["theta_deg"]; RG = z["range_m"]; Q = z["q_left"]
    dt = float(z["dt"]); T = TH.shape[0]
    th = TH[i0:]; rg = RG[i0:]; r0 = RG[i0 - 1]
    rel = rg / r0[None]
    tight_all = (th < 15).mean(); tight_late = (th[150:] < 15).mean(); tight_last300 = (th[-300:] < 15).mean()
    never = ((th < 15).sum(0) == 0).mean()
    end_bear = np.median(th[-1]); env_tight_end = (th[-1] < 15).mean()
    # per-env fraction tight after the first 150 control steps; envs with < 50 % are the tail
    pe = (th[150:] < 15).mean(0)
    tail = pe < 0.5
    below = rel < 0.95
    first_below = np.where(below.any(0), below.argmax(0), -1)
    lo, hi = z["limits_lo"], z["limits_hi"]
    q = Q[i0:]; onbox = ((q - lo[None, None]) < 0.02) | ((hi[None, None] - q) < 0.02)
    print(f"{Path(d).name}: tight all {tight_all:.3f} | after 150 {tight_late:.3f} | last 300 {tight_last300:.3f} | env never tight {never:.3f} | "
          f"end bearing med {end_bear:.2f} deg, envs tight at end {env_tight_end:.3f} | tail envs (<50% tight after 150) {tail.sum()}/{len(pe)}")
    print(f"    bearing p50/p90/p95 after 150: {np.percentile(th[150:],50):.2f}/{np.percentile(th[150:],90):.2f}/{np.percentile(th[150:],95):.2f}; "
          f"on-box (<0.02 rad) per joint after 150: {np.round(onbox[150:].mean((0,1)),3).tolist()}; tail envs on-box: {np.round(onbox[150:][:, tail].mean((0,1)),3).tolist() if tail.any() else '-'}")
    fb = first_below[first_below >= 0]
    print(f"    range: envs below 0.95 r0 {int(below.any(0).sum())}/{len(r0)}; first-below step med {np.median(fb) if fb.size else float('nan'):.0f} p10 {np.percentile(fb,10) if fb.size else float('nan'):.0f}; "
          f"steps below per env med {np.median(below.sum(0)):.0f}; min rel {rel.min():.4f} at control step {int(np.unravel_index(rel.argmin(), rel.shape)[0])}; "
          f"undershoot mm p50/p90/max {np.percentile(((0.95-rel.min(0)).clip(0)*r0)*1000,50):.2f}/{np.percentile(((0.95-rel.min(0)).clip(0)*r0)*1000,90):.2f}/{(((0.95-rel.min(0)).clip(0)*r0)*1000).max():.2f}; "
          f"r0 med {np.median(r0):.3f} m; frac steps in band [0.95,1.05] {((rel>=0.95)&(rel<=1.05)).mean():.4f}")
