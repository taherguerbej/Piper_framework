#!/usr/bin/env python3
"""AP-3.1 item 5, pass 1 (no Isaac, no adapter edit): the GATED occluder cue on the existing (b)+(g) logs.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_cue.py --device cuda

Scores exactly as `ap3_occ_map.py` does (its functions are imported; the loop is replicated with the
gate masks recorded per frame), on `p3_results/ap3/stop/true_vf_seed*` (the (b)+(g) re-run, stop = true_vf).
occ_n is AS LOGGED -- robot-link pixels are NOT excluded (that is pass 2, an adapter edit + GPU).

NEW pre-registration, declared as such: not (g)'s 0.85 (that bar failed on ALL frames). This is a different
population -- gate-open frames, 5 <= occ_n <= 20 px at 224x126, the shallow regime -- with STEP53 §7's
0.734 on 5-20 px as the rationale. Bars: same-sector (within 22.5 deg) >= 0.70 on gate-open frames AND
gate open on >= 0.25 of PARTIAL DRIVING frames. Both repeated for the first 30 steps after RECOVER entry.
"""
from __future__ import annotations
import argparse, glob, json, math, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C                                                      # noqa: E402
from ap3_occ_map import N_SECTOR, true_sector_hist, circ_mean, ang_diff_deg  # noqa: E402
from ap3_map import N_RESET_DRAWS, OCC_SEED_STREAM                          # noqa: E402
from isaac_so_arm101.perception import geometry as _pgeo, occluders         # noqa: E402

GATE_LO, GATE_HI, EARLY = 5, 20, 30
BARS = {"same_sector": 0.70, "gate_open_frac": 0.25}


def score_cell(cell: Path, dev, stride, leaf_k, border_px):
    a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    seed = int(json.loads((cell / "ap1_osc.json").read_text())["seed"])
    i0 = int(z["ctrl_start"]); T, N = a["c_hat"].shape
    VF = z["vf"][i0:i0 + T]; AMP = z["amp"][:T]; tgt = z["target_root"]
    CAM = (C.CAM1[0], C.CAM1[1], C.CAM1[2], C.CAM1[3], C.W_IMG, C.H_IMG, C.PAD)
    dcw = np.zeros((N, leaf_k, 3)); dnw = np.zeros((N, leaf_k, 3)); drw = np.zeros((N, leaf_k))
    for n in range(N):
        rng = np.random.default_rng(np.random.SeedSequence([seed, OCC_SEED_STREAM, n]))
        for _ in range(N_RESET_DRAWS):
            d = occluders.sample_leaf_discs(rng, np.zeros(3), occluders.LEAF_K_MAX)[:leaf_k]
        dcw[n] = np.stack([x.centre for x in d]) + tgt[n]; dnw[n] = np.stack([x.normal for x in d]); drw[n] = [x.radius_m for x in d]
    dcw_t, dnw_t, drw_t = (torch.tensor(v, device=dev) for v in (dcw, dnw, drw))
    rec = {k: [] for k in ("t", "env", "vf", "occ_n", "driving", "live", "scored", "d_arg", "d_cm", "d_px", "n_px_truth")}
    for t in range(0, T, stride):
        vf = VF[t]; part = (vf > 0.10) & (vf < 0.90); sel = np.nonzero(part)[0]
        if sel.size == 0:
            continue
        live = a["border_px"][t][sel] >= border_px
        op = torch.tensor(a["opt_pos_root"][t][sel].astype(np.float64), device=dev)
        Rm = torch.tensor(np.stack([_pgeo.quat_wxyz_to_matrix(q) for q in a["opt_quat_w"][t][sel].astype(np.float64)]), device=dev)
        RT = Rm.transpose(-1, -2)
        c_true = torch.tensor(a["p_cam_true"][t][sel].astype(np.float64), device=dev)
        dc = torch.einsum("bij,bkj->bki", RT, dcw_t[sel] - op[:, None, :]); dn = torch.einsum("bij,bkj->bki", RT, dnw_t[sel]); dr = drw_t[sel]
        B, K = dc.shape[0], dc.shape[1]
        zero = torch.zeros(B, 1, 3, dtype=torch.float64, device=dev); zn = zero.clone(); zn[..., 2] = 1.0
        zr = torch.zeros(B, 1, dtype=torch.float64, device=dev)
        nv0 = C.vf_perenv(c_true, zero, zn, zr, CAM, dtype=torch.float32)[1]
        occ_px = np.zeros((B, K))
        for k in range(K):
            nvk = C.vf_perenv(c_true, dc[:, k:k + 1], dn[:, k:k + 1], dr[:, k:k + 1], CAM, dtype=torch.float32)[1]
            occ_px[:, k] = (nv0 - nvk).clamp(min=0).cpu().numpy()
        fh_c = c_true / c_true.norm(dim=-1, keepdim=True).clamp(min=1e-12); fh_w = torch.einsum("bij,bj->bi", Rm, fh_c)
        rt_w, up_w = C.tangent_basis(fh_w); rt_c = torch.einsum("bji,bj->bi", Rm, rt_w); up_c = torch.einsum("bji,bj->bi", Rm, up_w)
        ct = c_true.cpu().numpy(); dcn = dc.cpu().numpy(); rtn = rt_c.cpu().numpy(); upn = up_c.cpu().numpy()
        ox = dcn[..., 0] / np.maximum(dcn[..., 2], 1e-9) - (ct[:, 0] / np.maximum(ct[:, 2], 1e-9))[:, None]
        oy = dcn[..., 1] / np.maximum(dcn[..., 2], 1e-9) - (ct[:, 1] / np.maximum(ct[:, 2], 1e-9))[:, None]
        ang_true = np.arctan2(ox * upn[:, None, 0] + oy * upn[:, None, 1], ox * rtn[:, None, 0] + oy * rtn[:, None, 1])
        th_true, _ = circ_mean(ang_true, occ_px, axis=1)
        # the pixel-exact truth in the SAME sectors as the estimate -- (g)'s d_px, the sector-vs-sector definition
        Ht = true_sector_hist(c_true, dc, dn, dr, CAM, rt_c, up_c).cpu().numpy()
        H = a["occ_sector"][t][sel].astype(np.float64)
        centres = (np.arange(N_SECTOR) + 0.5) * (2 * math.pi / N_SECTOR)
        th_arg = centres[H.argmax(1)]; th_cm, _ = circ_mean(np.broadcast_to(centres, H.shape), H, axis=1)
        ok = (H.sum(1) > 0) & (occ_px.sum(1) > 0) & live
        rec["t"].append(np.full(B, t)); rec["env"].append(sel); rec["vf"].append(vf[sel]); rec["occ_n"].append(H.sum(1))
        rec["driving"].append(AMP[t][sel] > 0.0); rec["live"].append(live); rec["scored"].append(ok)
        rec["d_arg"].append(ang_diff_deg(th_arg, th_true)); rec["d_cm"].append(ang_diff_deg(th_cm, th_true))
        rec["d_px"].append(ang_diff_deg(th_arg, centres[Ht.argmax(1)])); rec["n_px_truth"].append(Ht.sum(1))
    return {k: np.concatenate(v) for k, v in rec.items()}


def summarise(R, mask, tag):
    g = (R["occ_n"] >= GATE_LO) & (R["occ_n"] <= GATE_HI)
    drv = R["driving"] & mask
    open_frac = float((g & drv).sum() / max(drv.sum(), 1))
    sc = R["scored"] & g & mask & (R["n_px_truth"] > 0)          # (g)'s okpx mask: a truth sector must exist
    d = R["d_px"][sc]; da = R["d_arg"][sc]
    return {"tag": tag, "n_partial_driving": int(drv.sum()), "n_gate_open_driving": int((g & drv).sum()),
            "gate_open_frac": open_frac, "n_scored_gate_open": int(sc.sum()),
            "same_sector": float((d <= 22.5).mean()) if d.size else float("nan"),        # sector vs sector, (g)'s d_px
            "within_45": float((d <= 45.0).mean()) if d.size else float("nan"),
            "same_sector_vs_circmean": float((da <= 22.5).mean()) if da.size else float("nan"),   # d_arg, the harsher one
            "err_med": float(np.median(d)) if d.size else float("nan"),
            "pass_same_sector": bool(d.size and (d <= 22.5).mean() >= BARS["same_sector"]),
            "pass_gate_open": bool(open_frac >= BARS["gate_open_frac"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(ROOT / "p3_results/ap3/stop/true_vf_seed*"))
    ap.add_argument("--device", default="cuda"); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--leaf-k", type=int, default=3); ap.add_argument("--border-px", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=ROOT / "p3_results/ap31")
    args = ap.parse_args(); dev = torch.device(args.device)
    cells = [Path(p) for p in sorted(glob.glob(args.cells)) if (Path(p) / "adapter.npz").exists()]
    parts = [score_cell(c, dev, args.stride, args.leaf_k, args.border_px) for c in cells]
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(args.out / "cue_pass1_frames.npz", **R)
    S = [summarise(R, np.ones(len(R["t"]), bool), "all PARTIAL frames"), summarise(R, R["t"] < EARLY, f"first {EARLY} steps after RECOVER entry")]
    L = ["### AP-3.1 item 5, pass 1 — the gated occluder cue on the existing (b)+(g) logs", "",
         f"Cells: {[c.name for c in cells]}, stride {args.stride}. Gate = {GATE_LO} <= occ_n <= {GATE_HI} px at 224x126, occ_n AS LOGGED "
         "(robot-link pixels NOT excluded — unquantified contamination, pass 2's job). NEW pre-registration: same-sector >= 0.70 on "
         "gate-open frames AND gate open on >= 0.25 of PARTIAL DRIVING frames.", "",
         "| population | PARTIAL driving frames | gate open | gate-open frac (>= 0.25) | scored | same-sector, sector-vs-sector (>= 0.70) | within-45 | vs circ-mean | err med | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in S:
        v = "PASS" if (s["pass_same_sector"] and s["pass_gate_open"]) else ("FAIL: " + ", ".join(k for k, ok in (("same-sector", s["pass_same_sector"]), ("gate-open", s["pass_gate_open"])) if not ok))
        L.append(f"| {s['tag']} | {s['n_partial_driving']} | {s['n_gate_open_driving']} | **{s['gate_open_frac']:.3f}** | {s['n_scored_gate_open']} | "
                 f"**{s['same_sector']:.3f}** | {s['within_45']:.3f} | {s['same_sector_vs_circmean']:.3f} | {s['err_med']:.1f}° | **{v}** |")
    both = all(s["pass_same_sector"] and s["pass_gate_open"] for s in S)
    L += ["", "Comparator, STEP53 §7 (g): 0.734 on 5–20 px (1774 frames, stride 10, sector-vs-sector d_px, all PARTIAL frames); the 0.85 bar failed on all frames.",
          "", f"**Pass 1 {'PASSES both bars on both populations → pass 2 (adapter FK-mask edit + GPU re-run) is warranted' if both else 'FAILS → the cue is OUT of Stage 1 observation; pass 2 not run'}.**"]
    (args.out / "cue_pass1.md").write_text("\n".join(L) + "\n"); (args.out / "cue_pass1.json").write_text(json.dumps(S, indent=2))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
