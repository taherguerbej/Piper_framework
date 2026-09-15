#!/usr/bin/env python3
"""STEP85: is the vf gradient the good drivers use READABLE from what the actor sees (vf_hat, FRAME_STACK 4)?

CPU only, on the stored k1_mixed comparator cells (adapter.npz / ap2.npz). For each cell:
  * per-step |dvf_true| vs |dvf_hat| on driving LIVE rows (amp > 0, src == LIVE on both frames);
  * sign agreement / Pearson corr of (vf_hat[k] - vf_hat[k-lag]) with the true change, lag 1/4/10/30 steps
    (4 = RL_AP_OBS_SPEC_V1 FRAME_STACK, 30 = the memory driver's --mem-window);
  * the memory driver's own rule (30-step LSQ gradient of vf on executed displacement, floor 1.0 /m) run on
    vf_hat instead of true vf: angle to the true-vf gradient.
Nothing is changed, nothing privileged enters an observation; this is a readability audit of the obs contract.

    env -u PYTHONPATH .venv/bin/python scripts/rsl_rl/phased_vfhat_gradient_readability.py \
        --cells 'p3_results/stage0b/k1_mixed/*_seed1234[567]' --out p3_results/phaseD/analysis/vfhat_gradient_readability.json
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np

LAGS = (1, 4, 10, 30)
V_TAN = 0.30 * 0.0466   # m/s, A * V_MAX (STEP82 §2)
DT = 1.0 / 30.0


def one_cell(cell: str, W: int = 30, floor: float = 1.0, stride: int = 5) -> dict:
    a = np.load(f"{cell}/adapter.npz"); b = np.load(f"{cell}/ap2.npz")
    vf = b["vf"].astype(np.float64); vfh = a["vf_hat"].astype(np.float64)
    live = a["src"] == 0; amp = b["amp"] > 0
    T, N = vf.shape
    d1 = np.diff(vf, axis=0); dh1 = np.diff(vfh, axis=0)
    m = amp[1:] & live[1:] & live[:-1] & np.isfinite(dh1)
    out = {"cell": cell, "T": int(T), "N": int(N), "driving_live_rows": int(m.sum()),
           "abs_dvf_true_p50_p90": [float(x) for x in np.percentile(np.abs(d1[m]), [50, 90])],
           "abs_dvf_hat_p50_p90": [float(x) for x in np.percentile(np.abs(dh1[m]), [50, 90])], "lags": {}}
    for lag in LAGS:
        dt = vf[lag:] - vf[:-lag]; dth = vfh[lag:] - vfh[:-lag]
        mm = amp[lag:] & live[lag:] & live[:-lag] & np.isfinite(dth) & (np.abs(dt) > 1e-6)
        big = mm & (np.abs(dt) > 0.02)
        out["lags"][str(lag)] = {
            "ms": lag * DT * 1000, "mm_of_arc": lag * V_TAN * DT * 1000, "n": int(mm.sum()),
            "sign_agree": float((np.sign(dt[mm]) == np.sign(dth[mm])).mean()),
            "corr": float(np.corrcoef(dt[mm], dth[mm])[0, 1]),
            "sign_agree_true_change_gt_0p02": float((np.sign(dt[big]) == np.sign(dth[big])).mean()), "n_gt_0p02": int(big.sum())}
    dop = b["dop"]  # (T, N, 3) executed displacement per step, world
    errs, okh = [], []
    for k in range(W, T, stride):
        D = dop[k - W:k]; Yt = d1[k - W:k]; Yh = dh1[k - W:k]
        for n in range(N):
            if not (amp[k, n] and live[k - W:k, n].all() and np.isfinite(Yh[:, n]).all()):
                continue
            Xd = D[:, n, :]; G = Xd.T @ Xd + 1e-8 * np.eye(3)
            gt = np.linalg.solve(G, Xd.T @ Yt[:, n]); gh = np.linalg.solve(G, Xd.T @ Yh[:, n])
            if np.linalg.norm(gt) < floor:
                continue
            c = np.dot(gt, gh) / (np.linalg.norm(gt) * np.linalg.norm(gh) + 1e-12)
            errs.append(np.degrees(np.arccos(np.clip(c, -1, 1)))); okh.append(np.linalg.norm(gh) >= floor)
    errs = np.asarray(errs)
    out["lsq30_vfhat_vs_true"] = {"n": int(len(errs)), "angle_err_p50": float(np.percentile(errs, 50)),
                                  "angle_err_p90": float(np.percentile(errs, 90)), "within_45deg": float(np.mean(errs < 45)),
                                  "within_22p5deg": float(np.mean(errs < 22.5)), "vfhat_passes_floor": float(np.mean(okh))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cells = sorted(glob.glob(args.cells))
    res = [one_cell(c) for c in cells]
    pooled = {"within_45deg_lsq30": float(np.mean([r["lsq30_vfhat_vs_true"]["within_45deg"] for r in res])),
              "sign_agree_lag4": float(np.mean([r["lags"]["4"]["sign_agree"] for r in res])),
              "corr_lag4": float(np.mean([r["lags"]["4"]["corr"] for r in res])),
              "sign_agree_lag30": float(np.mean([r["lags"]["30"]["sign_agree"] for r in res])),
              "noise_to_signal_per_step": float(np.mean([r["abs_dvf_hat_p50_p90"][0] / r["abs_dvf_true_p50_p90"][0] for r in res]))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"cells": res, "pooled_mean_over_cells": pooled}, open(args.out, "w"), indent=1)
    for r in res:
        L = r["lsq30_vfhat_vs_true"]
        print(f"{Path(r['cell']).name:22s} |dvf| true/hat p50 {r['abs_dvf_true_p50_p90'][0]:.4f}/{r['abs_dvf_hat_p50_p90'][0]:.4f}  "
              f"lag4 agree {r['lags']['4']['sign_agree']:.3f} corr {r['lags']['4']['corr']:.3f}  lag30 agree {r['lags']['30']['sign_agree']:.3f}  "
              f"LSQ30 within45 {L['within_45deg']:.3f} err p50 {L['angle_err_p50']:.0f}deg (n={L['n']})")
    print("pooled:", json.dumps(pooled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
