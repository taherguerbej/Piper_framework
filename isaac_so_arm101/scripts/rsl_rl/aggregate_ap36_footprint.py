#!/usr/bin/env python3
"""AP-3.6 A (STEP60) — characterising the footprint ratio k. OFFLINE, existing logs, no GPU.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap36_footprint.py

k = (n_red / true_vf) / n_fp_hat   -- the footprint the truth implies, over the model's.

WHAT k ACTUALLY MEASURES (established from the source before any number is read; STEP59 called this
"the footprint model" and that was imprecise):

  * `true_vf` is `ap1_osc.vf_now` = `ap1_common.vf_perenv(p_cam_TRUE, leaf discs, CAMSS)[0]`, i.e.
    nv/nf from ONE analytic evaluator at the TRUE point WITH the occluders -- and at `CAMSS`, the
    intrinsics scaled by `--supersample 4` (4x linear, 16x pixel area).
  * `n_red` is the RENDERED red-pixel count at NATIVE resolution (`ap1_common.red_mask_t`).
  * `n_fp_hat` is `vf_perenv` at the CLAIMED point, no occluders, NATIVE resolution.

So k is not one model against another model. It is the RENDERER against the ANALYTIC silhouette, plus a
claimed-vs-true point term. The point term is measurable on its own -- (r_hat/r_true)^2 -- and STEP59
already put it at 1.006. Whatever k has beyond that is renderer-vs-analytic, and the leading suspect is
resolution: a pixel partly covered by a leaf is FRACTIONALLY occluded at 4x and ALL-OR-NOTHING at 1x.
That predicts k rising as true_vf falls below 1 and as occ_n rises, and NOT being a constant.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_b import load                                  # noqa: E402

OUT = ROOT / "p3_results/ap36"
CLEAR, T_NONE, BORDER = 0.90, 0.10, 20.0


def cells():
    for p in sorted((ROOT / "p3_results").glob("ap3[234]/**/adapter.npz")):
        yield p.parent


def q(x, name, edges=None, labels=None):
    """median k and n per bin."""
    out = []
    for lo, hi, lab in labels:
        m = (x >= lo) & (x < hi)
        out.append((lab, int(m.sum()), float(np.median(K[m])) if m.sum() >= 30 else float("nan")))
    return out


K = None


def main() -> int:
    global K
    kk, rt, bp, vv, on, th, tag = [], [], [], [], [], [], []
    ncell = 0
    for c in cells():
        try:
            a, z = load(c)
        except Exception:
            continue
        if "n_red" not in a or "n_fp_hat" not in a:
            continue
        ncell += 1
        vt = z["vf_aligned"]; T = min(vt.shape[0], a["n_red"].shape[0])
        vt = vt[:T]
        nred = a["n_red"][:T].astype(np.float64); nfp = a["n_fp_hat"][:T].astype(np.float64)
        chat = a["c_hat"][:T]; bord = a["border_px"][:T]
        live = (chat >= T_NONE) & (bord >= BORDER)
        sel = live & (vt >= CLEAR) & (nfp > 0) & (vt > 1e-6) & (nred > 0)
        if not sel.any():
            continue
        k = (nred / vt) / nfp
        pct = a["p_cam_true"][:T]
        theta = np.degrees(np.arccos(np.clip(pct[..., 2] / np.maximum(np.linalg.norm(pct, axis=-1), 1e-9), -1, 1)))
        kk.append(k[sel]); rt.append(a["r_true"][:T][sel]); bp.append(bord[sel])
        vv.append(vt[sel]); on.append(a["occ_n"][:T][sel].astype(np.float64)); th.append(theta[sel])
        tag.append(np.full(int(sel.sum()), c.name))
    K = np.concatenate(kk); RT = np.concatenate(rt); BP = np.concatenate(bp)
    VV = np.concatenate(vv); ON = np.concatenate(on); TH = np.concatenate(th)

    L = [f"### AP-3.6 A (STEP60) — the footprint ratio k, on {len(K):,} CLEAR+LIVE frames of {ncell} cells", "",
         "`k = (n_red / true_vf) / n_fp_hat`. **k is the RENDERER against the ANALYTIC silhouette**, not one "
         "footprint model against another: `true_vf` is `vf_perenv` at the TRUE point with occluders at "
         "**4x supersample** (`CAMSS`), while `n_red` is the rendered red mask and `n_fp_hat` is `vf_perenv` "
         "at the claimed point at **native** resolution. The claimed-point term alone is "
         "`(r_hat/r_true)^2` = 1.006 (STEP59).", "",
         f"**Overall:** median **{np.median(K):.4f}**, mean {K.mean():.4f}, "
         f"p10 {np.percentile(K, 10):.4f}, p90 {np.percentile(K, 90):.4f}, "
         f"IQR {np.percentile(K, 75) - np.percentile(K, 25):.4f}, sd {K.std():.4f}.", ""]

    bins = {
        "true range r_true (m)": (RT, [(0.0, .35, "< 0.35"), (.35, .45, "0.35–0.45"), (.45, .55, "0.45–0.55"),
                                       (.55, .70, "0.55–0.70"), (.70, 9., ">= 0.70")]),
        "border px (claimed kp to image edge)": (BP, [(20, 30, "20–30"), (30, 45, "30–45"), (45, 60, "45–60"),
                                                      (60, 1e9, ">= 60")]),
        "true vf": (VV, [(.90, .95, "0.90–0.95"), (.95, .99, "0.95–0.99"), (.99, 1.001, "0.99–1.00")]),
        "occluder pixels in footprint (occ_n)": (ON, [(0, 1, "0"), (1, 10, "1–9"), (10, 50, "10–49"),
                                                      (50, 1e9, ">= 50")]),
        "bearing theta (deg, true)": (TH, [(0, 5, "< 5"), (5, 10, "5–10"), (10, 20, "10–20"), (20, 1e9, ">= 20")]),
    }
    for name, (x, labs) in bins.items():
        L += [f"**k by {name}**", "", "| bin | frames | median k |", "|---|---|---|"]
        for lab, n, med in q(x, name, labels=labs):
            L.append(f"| {lab} | {n:,} | {med:.4f} |" if np.isfinite(med) else f"| {lab} | {n:,} | — |")
        L.append("")

    # the decisive contrast: unoccluded vs occluded
    un = ON < 1; oc = ON >= 1
    L += ["**The decisive contrast — is k a constant?**", "",
          "| population | frames | median k |", "|---|---|---|",
          f"| occ_n = 0 (no occluder in the footprint) | {int(un.sum()):,} | {np.median(K[un]):.4f} |",
          f"| occ_n >= 1 (occluded) | {int(oc.sum()):,} | {np.median(K[oc]):.4f} |", "",
          f"k at zero occlusion is **{np.median(K[un]):.4f}**; with occlusion **{np.median(K[oc]):.4f}**. "]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "k.md").write_text("\n".join(L) + "\n")
    np.savez_compressed(OUT / "k.npz", k=K, r_true=RT, border=BP, vf=VV, occ_n=ON, theta=TH)
    (OUT / "k.json").write_text(json.dumps(
        {"n_frames": int(K.size), "n_cells": ncell, "median": float(np.median(K)),
         "p10": float(np.percentile(K, 10)), "p90": float(np.percentile(K, 90)), "sd": float(K.std()),
         "median_unocc": float(np.median(K[un])), "median_occ": float(np.median(K[oc])),
         "n_unocc": int(un.sum()), "n_occ": int(oc.sum())}, indent=2))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
