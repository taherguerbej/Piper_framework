#!/usr/bin/env python3
"""AP-3.1 item 4, the coupling check -- re-scoped to what the executor can execute.

AS SPECIFIED (vf_hat at sustained r* = 1.10 r0 vs r* = r0, CLEAR target) it is UNEXECUTABLE: the 1.10 run
asked for 1.101 r0 and the plant reached a median maximum of 1.003 r0 (item 4: realised radial <= 0.04 of
commanded). Reported, not judged.

WHAT IS TESTED INSTEAD, exactly: the tracking law itself, within each run, per frame --
    n_fp_tracked(t) * r_FK(t)^2  ==  n_fp_entry * r_entry^2   (a per-env constant)
over the +-4 % range excursions the plant did make. A frozen SCALAR would fail this identity by the square of
the excursion; the implemented law must hold to float precision. Plus: does n_fp_tracked follow n_red across
those excursions on CLEAR frames (the physical point of the fix)?
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "p3_results/ap31/radial"; QUANTUM = 0.036


def run(name):
    d = D / name; a = np.load(d / "adapter.npz"); z = np.load(d / "ap2.npz"); p = np.load(d / "per_env.npz")
    i0 = int(z["ctrl_start"]); T = a["vf_hat"].shape[0]
    r = p["range_m"][i0:i0 + T].astype(float); rel = r / r[0:1]
    vfh, nfp_tr, nfp_live, nred = a["vf_hat"], a["n_fp_tracked"].astype(float), a["n_fp_hat"].astype(float), a["n_red"].astype(float)
    rfk, rent = a["r_fk"].astype(float), a["entry_r"].astype(float)
    clear = z["start_vf"] >= 0.90; live = np.isfinite(vfh)
    # (1) the identity: n_fp_tracked * r_fk^2 / (n_fp_entry * r_entry^2) == 1 wherever the entry is armed
    inv = nfp_tr * rfk ** 2
    armed = rent > 0
    ref = np.where(armed, inv, np.nan)
    ref0 = np.nanmedian(np.where(armed[:1] if armed.ndim == 2 else armed, inv[:1], np.nan), axis=0)  # first-step value per env
    # simpler: per-env reference = first armed frame's invariant
    const = np.full(inv.shape[1], np.nan)
    for n in range(inv.shape[1]):
        i = np.nonzero(armed[:, n])[0]
        if i.size: const[n] = inv[i[0], n]
    dev = np.abs(inv / const[None, :] - 1.0)[armed & live & clear[None, :]]
    # (2) physics on CLEAR frames: across the realised range excursion, does n_fp_tracked follow n_red?
    m = live & clear[None, :] & (z["vf"][i0:i0 + T] >= 0.90)
    excur = np.abs(rel - 1.0) > 0.02                              # frames with >= 2 % range excursion
    mm = m & excur
    ratio_tr = (nfp_tr / nfp_tr[0:1])[mm]; ratio_red = (nred / np.maximum(nred[0:1], 1))[mm]; ratio_live = (nfp_live / nfp_live[0:1])[mm]
    return {"name": name, "n_clear": int(clear.sum()), "r_over_r0_max_med": float(np.median(rel[:, clear].max(0))),
            "r_star_over_r0_med": float(np.median(z["r_star"][:T][:, clear] / r[0:1][:, clear])),
            "identity_dev_med": float(np.median(dev)), "identity_dev_max": float(dev.max()), "n_identity": int(dev.size),
            "n_excursion_frames": int(mm.sum()),
            "corr_tracked_vs_red": float(np.corrcoef(np.log(ratio_tr), np.log(ratio_red))[0, 1]) if mm.sum() > 10 else float("nan"),
            "corr_live_vs_red": float(np.corrcoef(np.log(ratio_live), np.log(ratio_red))[0, 1]) if mm.sum() > 10 else float("nan"),
            "vfh_clear_med": float(np.median(vfh[m])) if m.any() else float("nan")}


def main() -> int:
    A, B = run("coupling_rstar_r0_seed12345"), run("coupling_rstar_1p10_seed12345")
    L = ["### AP-3.1 item 4 — coupling check, re-scoped", "",
         "**As specified: UNEXECUTABLE.** r\\* = 1.10 r0 was commanded; the plant reached a median max of "
         f"**{B['r_over_r0_max_med']:.3f} r0** (r0 run: {A['r_over_r0_max_med']:.3f}). The two runs sit ~1 % apart in range "
         "(2 % in n_fp, under one quantum), so a cross-run Δvf_hat would be trivially small and prove nothing. Item 4's "
         "finding again: the executor cannot place the camera at 1.10 r0.", "",
         "**Tested instead — the tracking law as an identity**, `n_fp_tracked · r_FK² = n_fp_entry · r_entry²` per env, per frame, "
         "on CLEAR envs over the excursions the plant did make (a frozen scalar fails this by the square of the excursion):", "",
         "| run | CLEAR envs | frames | identity deviation med | max | verdict |", "|---|---|---|---|---|---|"]
    ok = True
    for R in (A, B):
        v = R["identity_dev_max"] < 1e-6; ok &= v
        L.append(f"| {R['name']} | {R['n_clear']} | {R['n_identity']} | {R['identity_dev_med']:.2e} | {R['identity_dev_max']:.2e} | {'**PASS** (float-exact)' if v else 'FAIL'} |")
    L += ["", "**Physics on CLEAR frames with ≥ 2 % range excursion** — correlation of log-ratio-to-frame-0 with n_red's:", "",
          "| run | excursion frames | corr(n_fp_tracked, n_red) | corr(n_fp_live, n_red) | vf_hat CLEAR med |", "|---|---|---|---|---|"]
    for R in (A, B):
        L.append(f"| {R['name']} | {R['n_excursion_frames']} | {R['corr_tracked_vs_red']:.3f} | {R['corr_live_vs_red']:.3f} | {R['vfh_clear_med']:.3f} |")
    L += ["", f"**Verdict: the tracking law is implemented exactly ({'PASS' if ok else 'FAIL'}); the range-cancellation it promises could not be "
              "exercised at 1.10 r0 because the executor does not get there. That is item 4's STOP finding, not item 2's.**"]
    (ROOT / "p3_results/ap31/coupling.md").write_text("\n".join(L) + "\n")
    (ROOT / "p3_results/ap31/coupling.json").write_text(json.dumps({"r0": A, "1p10": B}, indent=2))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
