"""STEP28 C -- can any EXISTING Phase C output tell in-frustum from out-of-frustum?

The adapter needs to know when the target has left the image, because that is the only
genuine unavailability in the adopted deployment config (STEP27 section 6: bearing is emitted
whenever the target is IN the image, and a hold fires only when it is not). If an output the
network already produces separates the two, the adapter reads it and no head change is needed.

POPULATION. The pilot's HIDDEN frames are the only ones that contain both classes:
715 in-frustum / 601 out-of-frustum. CLEAR (3,004) and PARTIAL (680) are in-frustum BY
DEFINITION -- `classify_regime` sends anything out-of-frustum to HIDDEN -- so they carry no
within-population contrast and serve as the negative control: a genuine in-frustum detector
must place them with the in-frustum HIDDEN frames, not with the out-of-frustum ones.

SIGNALS, all read off the existing forward pass, zero new parameters:
  * `c_hat`            -- sigmoid of the head_sc confidence logit (the OC-1 output).
  * `heat_peak`        -- max of the spatial softmax over the keypoint heatmap.
  * `heat_entropy`     -- Shannon entropy of that same distribution, in nats.
  * `kp_edge_dist_px`  -- distance from the regressed keypoint to the nearest image edge.

REPORT ONLY. Adding an `in_frustum` output to `head_sc` is a recorded change with new
parameters and is NOT decided here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p4_smoke_p2 as p4          # noqa: E402
import p4_phase_c as pc           # noqa: E402

DATA = "p3_results/p4_pilot_5k/isaac_smoke.npz"
CKPTS = {
    20260901: "p3_results/p4_smoke_p2/20260902_161605_phasec_seed20260901/phaseC_seed20260901_selected.pt",
    20260902: "p3_results/p4_smoke_p2/20260902_162126_phasec_seed20260902/phaseC_seed20260902_selected.pt",
    20260903: "p3_results/p4_smoke_p2/20260902_162647_phasec_seed20260903/phaseC_seed20260903_selected.pt",
}
BAR = 0.95


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Tie-averaged rank AUROC. `y` True == positive == IN-FRUSTUM."""
    y = y.astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


@torch.no_grad()
def signals(net, idx, bs=256):
    net.eval()
    out = {k: [] for k in ("c_hat", "heat_peak", "heat_entropy", "kp_edge_dist_px")}
    Kt = torch.tensor(pc.D.K, dtype=torch.float32, device=pc.DEV)
    H, W = pc.D.H, pc.D.W
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, d = pc.D.batch(b)
        o = net(x.to(pc.DEV), d.to(pc.DEV), Kt)
        p = torch.softmax(o["logit"].flatten(2), -1)            # (B,1,h*w)
        out["c_hat"].append(torch.sigmoid(o["conf_logit"]).cpu().numpy())
        out["heat_peak"].append(p.max(-1).values.squeeze(-1).cpu().numpy())
        out["heat_entropy"].append(
            (-(p * (p + 1e-12).log()).sum(-1)).squeeze(-1).cpu().numpy())
        u, v = o["u"], o["v"]
        edge = torch.minimum(torch.minimum(u, W - u), torch.minimum(v, H - v))
        out["kp_edge_dist_px"].append(edge.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    t0 = time.perf_counter()
    pc.D = p4.Data(DATA)
    pc.D.VF = pc.D.z["visible_fraction"].astype(np.float32)
    pc.D.INFR = pc.D.z["in_frustum"].astype(bool)
    p4.D = pc.D
    reg, infr = pc.D.REG, pc.D.INFR
    hid = np.nonzero(reg == 2)[0]
    print(f"HIDDEN n={len(hid)}  in-frustum {int(infr[hid].sum())} / out {int((~infr[hid]).sum())}")
    print(f"CLEAR n={int((reg==0).sum())}  PARTIAL n={int((reg==1).sum())}  "
          f"(both 100% in-frustum: {bool(infr[reg<2].all())})")

    names = ["c_hat", "heat_peak", "heat_entropy", "kp_edge_dist_px"]
    res, per_seed = {n: {} for n in names}, {}
    for seed, ck in CKPTS.items():
        net = pc.make_net_c(offset="ray").to(pc.DEV)
        net.load_state_dict(torch.load(ck, map_location=pc.DEV))
        sig_h = signals(net, hid)
        y = infr[hid]                                    # positive == in-frustum
        vis = np.nonzero(reg < 2)[0]
        sig_v = signals(net, vis)
        per_seed[seed] = {}
        for n in names:
            # Orientation-free: a signal that separates in EITHER direction is usable, so
            # report max(a, 1-a) and record which way it points.
            a = auroc(sig_h[n], y)
            res[n][seed] = a
            # negative control: CLEAR+PARTIAL (all in-frustum) vs the out-of-frustum HIDDEN
            a_ctl = auroc(np.concatenate([sig_v[n], sig_h[n][~y]]),
                          np.concatenate([np.ones(len(vis), bool), np.zeros((~y).sum(), bool)]))
            per_seed[seed][n] = {
                "auroc_hidden_infrustum": a, "auroc_oriented": max(a, 1 - a),
                "direction": "higher=in-frustum" if a >= 0.5 else "higher=OUT-of-frustum",
                "auroc_control_clearpartial_vs_oof": a_ctl,
                "mean_in": float(sig_h[n][y].mean()), "mean_out": float(sig_h[n][~y].mean()),
                "mean_clear_partial": float(sig_v[n].mean()),
            }

    print(f"\n{'signal':<18}{'AUROC per seed (in-frustum +)':>34}{'oriented min':>14}"
          f"{'control (C+P vs OOF)':>24}  verdict")
    print("-" * 108)
    best = (None, 0.0)
    for n in names:
        a = [res[n][s] for s in CKPTS]
        orient = [max(x, 1 - x) for x in a]
        ctl = [per_seed[s][n]["auroc_control_clearpartial_vs_oof"] for s in CKPTS]
        ctl_o = [max(x, 1 - x) for x in ctl]
        v = "USABLE" if min(orient) >= BAR else "below bar"
        if min(orient) > best[1]:
            best = (n, min(orient))
        print(f"{n:<18}{'/'.join(f'{x:.4f}' for x in a):>34}{min(orient):>14.4f}"
              f"{'/'.join(f'{x:.4f}' for x in ctl_o):>24}  {v}")
    print(f"\nmeans on HIDDEN (in-frustum vs out) and on CLEAR+PARTIAL, seed {list(CKPTS)[0]}:")
    s0 = list(CKPTS)[0]
    for n in names:
        d = per_seed[s0][n]
        print(f"  {n:<18} in {d['mean_in']:10.4f}   out {d['mean_out']:10.4f}   "
              f"C+P {d['mean_clear_partial']:10.4f}   ({d['direction']})")

    wall = time.perf_counter() - t0
    print(f"\nBEST: {best[0]} at oriented AUROC {best[1]:.4f} across seeds "
          f"({'>= ' if best[1] >= BAR else '< '}{BAR} bar)")
    print(f"RECOMMENDATION: {'existing signal ' + best[0] if best[1] >= BAR else 'NO EXISTING SIGNAL'}")
    print(f"wall {wall:.1f} s")
    out = Path("p3_results/p4_smoke_p2/frustum_separability.json")
    out.write_text(json.dumps({"per_seed": per_seed, "bar": BAR,
                               "best": {"signal": best[0], "auroc": best[1]},
                               "wall_s": wall}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
