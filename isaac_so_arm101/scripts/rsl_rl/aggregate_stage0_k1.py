#!/usr/bin/env python3
"""STAGE-0 -- the matched baseline table on the direct-start K=1 distribution, and the A/A band.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_stage0_k1.py [ROOT]

Readouts are STAGE0_PREREG_2026-09-09.md's. Every stop-related quantity is scored at the ALIGNED index
[k-1] (STEP61 section 2: the stop reads vf_prev). The four termination buckets are never merged.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "p3_results/stage0/k1_direct"
STALL_CMD_MPS, STALL_EXEC_MPS, STALL_STEPS = 0.020, 0.002, 20


def buckets(cell: Path):
    j = json.loads((cell / "ap1_osc.json").read_text()); z = np.load(cell / "ap2.npz")
    i0 = int(z["ctrl_start"]); S = int(j["ap2"]["horizon"]); D = int(j["ap2"]["drive_steps"])
    # the stop may fire during the POST/hold window too, so keep every row after take-over
    vf = z["vf"][i0:]                                # (D+post+1, N) analytic vf from the start state
    ex, tex = z["exit_step"], z["true_exit_step"]    # the (p) stop, and the TRUE exit
    N = ex.shape[0]
    # ALIGNED: the stop at step k was decided on the state at k-1
    vf_at_stop = np.full(N, np.nan)
    for n in range(N):
        if ex[n] >= 0:
            vf_at_stop[n] = vf[min(max(ex[n] - 1, 0), vf.shape[0] - 1), n]
    stopped = ex >= 0
    A = stopped & (vf_at_stop >= 0.90)               # SUCCESS
    B = stopped & (vf_at_stop < 0.90)               # FALSE STOP (terminal, logged)
    reached = tex >= 0
    # STALL: commanded > 20 mm/s and executed < 2 mm/s for 20 consecutive steps
    vc, ve, amp = z["v_cmd"][:D], z["v_exec"][:D], z["amp"][:D]
    bad = (vc > STALL_CMD_MPS) & (ve < STALL_EXEC_MPS) & (amp > 0)
    stall = np.zeros(N, bool)
    for n in range(N):
        r = 0
        for t in range(D):
            r = r + 1 if bad[t, n] else 0
            if r >= STALL_STEPS:
                stall[n] = True; break
    C = (~stopped) & (~stall)                        # TIMEOUT
    Dd = (~stopped) & stall                          # STALL
    s150 = reached & (tex <= 150); s300 = reached & (tex <= D)
    ttc = tex[reached].astype(float)
    eoc = np.where(vc > 1e-9, ve / np.maximum(vc, 1e-9), np.nan)
    return dict(
        n=N, sA=int(A.sum()), sB=int(B.sum()), sC=int(C.sum()), sD=int(Dd.sum()),
        s150=int(s150.sum()), s300=int(s300.sum()),
        ttc_med=float(np.median(ttc)) if ttc.size else np.nan,
        ttc_p90=float(np.percentile(ttc, 90)) if ttc.size else np.nan,
        stop_true_clear=float(A.sum() / max(stopped.sum(), 1)), n_stopped=int(stopped.sum()),
        never_stopped=int((~stopped).sum()),
        clear_no_stop=int((reached & ~stopped).sum()),
        clear_stop_late=int((reached & stopped & (ex > tex)).sum()),
        exec_med=float(np.nanmedian(eoc)), blocked=float(np.nanmean(eoc < 0.05)),
        clr_min=float(np.load(cell / "per_env.npz")["inter_arm_min"].min()),
        right_drift=float(j["right_static"]["meas_max_abs_drift_rad"]),
        right_over=int(j["right_static"]["n_envs_over_bar"]),
        start_vf=np.load(cell / "start_state.npz")["vf"],
        near=np.load(cell / "start_state.npz")["nearest_clear_m"],
        xfrac=np.load(cell / "start_state.npz")["exec_frac"],
        s300_mask=s300, acc=json.loads((cell / "ap1_osc.json").read_text())["start_state"]["acceptance_per_draw"])


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    cells = sorted(p for p in root.iterdir() if (p / "ap1_osc.json").exists())
    by = defaultdict(list)
    for c in cells:
        drv = "aa_memory" if c.name.startswith("aa_") else c.name.split("_seed")[0]
        by[drv].append((c, buckets(c)))
    print(f"STAGE-0 K=1 direct-start baselines -- {root}\n")
    hdr = ("| driver | envs | succ@150 | succ@300 | t-CLEAR med/p90 | A succ | B false stop | C timeout | D stall "
           "| stop@trueCLEAR | never stopped | CLEAR no stop | exec/cmd | blocked | min clr (m) | right drift |")
    print(hdr); print("|" + "---|" * (hdr.count("|") - 1))
    agg = {}
    for drv in ("circle", "memory", "oracle", "aa_memory"):
        if drv not in by:
            continue
        rows = [b for _, b in by[drv]]
        n = sum(r["n"] for r in rows)
        f = lambda k: sum(r[k] for r in rows)
        agg[drv] = dict(n=n, s150=f("s150"), s300=f("s300"), A=f("sA"), B=f("sB"), C=f("sC"), D=f("sD"))
        print(f"| {drv} | {n} | {f('s150')/n:.3f} ({f('s150')}) | {f('s300')/n:.3f} ({f('s300')}) | "
              f"{np.median([r['ttc_med'] for r in rows]):.0f} / {np.median([r['ttc_p90'] for r in rows]):.0f} | "
              f"{f('sA')} | {f('sB')} | {f('sC')} | {f('sD')} | "
              f"{np.mean([r['stop_true_clear'] for r in rows]):.3f} | {f('never_stopped')} | {f('clear_no_stop')} | "
              f"{np.median([r['exec_med'] for r in rows]):.3f} | {np.mean([r['blocked'] for r in rows]):.3f} | "
              f"{min(r['clr_min'] for r in rows):.3f} | {max(r['right_drift'] for r in rows):.4f} |")
    if "aa_memory" in by:
        reps = [b for _, b in by["memory"] if True][:1] + [b for _, b in by["aa_memory"]]
        for k in ("s150", "s300"):
            v = [r[k] for r in reps]
            print(f"\nwithin-batch repeats of memory@12345, {k}: {v} (spread {max(v) - min(v)} envs on {reps[0]['n']})")
        print("NOTE: within-batch repeats are NOT the A/A band. These cells are not bit-reproducible -- the\n"
              "renderer varies across processes, the student's claims follow, and a stop can fire a step or two\n"
              "differently. The band MEASURED from 11 paired cells across two independent batches is 1 env on 128\n"
              "(~1.7 pooled over 3 seeds); see HANDOFF_STEP64 section 2. The binding uncertainty for a driver\n"
              "comparison is the BETWEEN-SEED spread, printed per driver by stage0 analysis, not this number.")
    print("\n--- start distribution (all cells pooled) ---")
    allb = [b for rows in by.values() for _, b in rows]
    sv = np.concatenate([b["start_vf"] for b in allb]); nc = np.concatenate([b["near"] for b in allb])
    xf = np.concatenate([b["xfrac"] for b in allb])
    print(f"acceptance per draw: {np.mean([b['acc'] for b in allb]):.3f}")
    print(f"start vf   p10/p50/p90: {np.percentile(sv,10):.3f} / {np.percentile(sv,50):.3f} / {np.percentile(sv,90):.3f}")
    print(f"nearest-CLEAR cm      : {np.nanpercentile(nc,10)*100:.1f} / {np.nanpercentile(nc,50)*100:.1f} / {np.nanpercentile(nc,90)*100:.1f}  (none within 14 cm: {int(np.isnan(nc).sum())}/{nc.size})")
    print(f"exec_frac             : {np.percentile(xf,10):.2f} / {np.percentile(xf,50):.2f} / {np.percentile(xf,90):.2f}")
    print("\n--- item 14: success@300 by nearest-CLEAR x executable fraction (all drivers pooled) ---")
    nb = [(0, .03), (.03, .07), (.07, .14)]; xb = [(0, .5), (.5, .9), (.9, 1.01)]
    m300 = np.concatenate([b["s300_mask"] for b in allb])
    print(f"| nearest-CLEAR \\ exec_frac | " + " | ".join(f"[{a:.1f},{b:.1f})" for a, b in xb) + " |")
    print("|---|---|---|---|")
    for lo, hi in nb + [(np.nan, np.nan)]:
        lbl = "none within 14 cm" if np.isnan(lo) else f"{lo*100:.0f}-{hi*100:.0f} cm"
        sel0 = np.isnan(nc) if np.isnan(lo) else ((nc >= lo) & (nc < hi))
        cells_ = []
        for xa, xz in xb:
            m = sel0 & (xf >= xa) & (xf < xz)
            cells_.append("--" if m.sum() < 5 else f"{m300[m].mean():.2f} (n={int(m.sum())})")
        print(f"| {lbl} | " + " | ".join(cells_) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
