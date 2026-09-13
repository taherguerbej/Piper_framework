#!/usr/bin/env python3
"""AP-0 part 3/4 -- THE FROZEN STUDENT UNDER LEAVES. Existing checkpoint only, no training.

    env -u PYTHONPATH .venv/bin/python -u scripts/vision/ap0_student_under_leaves.py \\
        --set K3=p3_results/ap0/leaf_k3/isaac_smoke.npz --set K6=... --set K10=... --set sphere=... \\
        --pilot /mnt/data/datasets/p4/pilot_5k_ld1/isaac_smoke.npz --out p3_results/ap0/student

Run from the repo root (p4_phase_c inserts `src` relative to the cwd). Scores the Phase C student
(`phaseC_seed20260902_selected.pt`, the checkpoint the live demo runs) on frames the batched P3
generator rendered at settled postures with AP-0 leaf occluders (K = 3 / 6 / 10) and, beside them,
with the pilot's sphere occluder -- the TRAINED distribution. The pilot's own TEST split
(< 1.0 m, the Gc1 population) is scored the same way as the reference calibration.

TABLES, per set (the STEP25 reliability layout, plus the vf-binned view the gate is on):
  * c_hat vs TRUE vf: 10 equal-width bins over vf, per bin n / mean vf / mean c_hat / gap
    (mean c_hat - mean vf). The confidence head was trained with BCE(c_hat, vf), so E[c_hat | vf]
    should track vf. PRE-REGISTERED: |gap| < 0.1 per bin (bins with n >= 10 judged; smaller bins
    reported, not judged);
  * the STEP25 layout: 10 bins over c_hat, per bin n / mean c_hat / frac correct at 10 mm / mean vf,
    and ECE;
  * keypoint error |uv_pred - uv_star| (px) vs vf bin, med / p90 (frames with a finite uv_star);
  * bearing error by regime, med / p95. PRE-REGISTERED: PARTIAL-under-leaves median < 2 deg;
  * claim precision at 10 mm (c_hat >= T_range = 0.90), false claims by regime, recall on CLEAR;
  * spot-check: 12 frames per set (4 CLEAR / 4 PARTIAL / 4 HIDDEN where available), GT white +,
    student gold +, 6x upscale, vf / c_hat / claim in the file name and in the printed table.
STOP RULE (task): if c_hat is miscalibrated under leaves, report it -- the mode switch is
unreliable and the fix is the student, not the policy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4_phase_c as pc  # noqa: E402  (imports p4_smoke_p2 by spec; needs cwd = repo root)
from isaac_so_arm101.perception import labels  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--set", action="append", default=[], help="name=path/to/isaac_smoke.npz (repeatable)")
ap.add_argument("--pilot", type=Path, default=Path("/mnt/data/datasets/p4/pilot_5k_ld1/isaac_smoke.npz"))
ap.add_argument("--ckpt", type=Path, default=ROOT / "p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--spotcheck", type=int, default=12)
ap.add_argument("--gap-bar", type=float, default=0.10)
ap.add_argument("--bearing-bar-deg", type=float, default=2.0)
ap.add_argument("--min-bin-n", type=int, default=10)
args = ap.parse_args()

T0 = time.perf_counter()
T_RANGE, T_NONE, ERR_BAR = pc.T_RANGE, pc.T_NONE, pc.ERR_BAR_MM
REG = ["CLEAR", "PARTIAL", "HIDDEN"]
EDGES = np.linspace(0.0, 1.0, 11)


def bins_of(x):
    """10 equal-width bins over [0, 1]; the last bin closed (STEP25's `reliability`)."""
    b = np.minimum((np.asarray(x) * 10).astype(int), 9)
    return b


def load_student():
    net = pc.make_net_c(offset="ray").to(pc.DEV)
    net.load_state_dict(torch.load(args.ckpt, map_location=pc.DEV)); net.eval()
    return net


def score(net, D, idx):
    """Per-frame arrays through the SAME `predict_c` / `bearing_deg` the Phase C report uses."""
    if not hasattr(D, "VF"):                      # p4_phase_c attaches these in its own main(); same source columns
        D.VF = D.z["visible_fraction"].astype(np.float32); D.INFR = D.z["in_frustum"].astype(bool)
    pc.D = D
    xyz, c, u, v = pc.predict_c(net, idx)
    pcs = D.PC[idx]
    err = np.linalg.norm(xyz - pcs, axis=-1) * 1000.0
    uvs = D.UV[idx]
    kp = np.where(np.isfinite(uvs).all(1), np.hypot(u - uvs[:, 0], v - uvs[:, 1]), np.nan)
    return {"idx": idx, "err_mm": err, "c_hat": c, "u": u, "v": v, "bearing_deg": pc.bearing_deg(u, v, pcs, D.K), "kp_px": kp,
            "regime": D.REG[idx], "vf": D.VF[idx], "in_frustum": D.INFR[idx], "range_m": np.linalg.norm(pcs, axis=-1)}


def tables(fr):
    c, vf, err, reg, bg, kp = fr["c_hat"], fr["vf"], fr["err_mm"], fr["regime"], fr["bearing_deg"], fr["kp_px"]
    correct = err <= ERR_BAR
    out = {"n": int(len(c)), "n_by_regime": [int((reg == k).sum()) for k in range(3)], "vf_bins": [], "chat_bins": [], "kp_by_vf": [], "bearing_by_regime": {}, "claims": {}}
    bv = bins_of(vf)
    for k in range(10):
        m = bv == k
        row = {"lo": float(EDGES[k]), "hi": float(EDGES[k + 1]), "n": int(m.sum())}
        if m.any():
            row.update(mean_vf=float(vf[m].mean()), mean_c_hat=float(c[m].mean()), gap=float(c[m].mean() - vf[m].mean()), frac_claim=float((c[m] >= T_RANGE).mean()),
                       frac_correct=float(correct[m].mean()))
        out["vf_bins"].append(row)
        kpm = kp[m]; kpm = kpm[np.isfinite(kpm)]
        out["kp_by_vf"].append({"lo": float(EDGES[k]), "hi": float(EDGES[k + 1]), "n": int(len(kpm)), "med": float(np.median(kpm)) if len(kpm) else float("nan"), "p90": float(np.percentile(kpm, 90)) if len(kpm) else float("nan")})
    bc = bins_of(c)
    ece = 0.0
    for k in range(10):
        m = bc == k
        row = {"lo": float(EDGES[k]), "hi": float(EDGES[k + 1]), "n": int(m.sum())}
        if m.any():
            row.update(mean_c_hat=float(c[m].mean()), frac_correct=float(correct[m].mean()), mean_vf=float(vf[m].mean()))
            ece += m.sum() * abs(row["mean_c_hat"] - row["frac_correct"])
        out["chat_bins"].append(row)
    out["ece"] = float(ece / max(len(c), 1))
    for k in range(3):
        m = reg == k
        out["bearing_by_regime"][REG[k]] = {"n": int(m.sum()), "med": float(np.median(bg[m])) if m.any() else float("nan"), "p95": float(np.percentile(bg[m], 95)) if m.any() else float("nan"),
                                            "mean_c_hat": float(c[m].mean()) if m.any() else float("nan")}
    claim = c >= T_RANGE
    out["claims"] = {"T_range": T_RANGE, "n_claims": int(claim.sum()), "precision_10mm": float(correct[claim].mean()) if claim.any() else float("nan"),
                     "n_false_10mm": int((claim & ~correct).sum()), "false_by_regime": [int((claim & ~correct & (reg == k)).sum()) for k in range(3)],
                     "claims_by_regime": [int((claim & (reg == k)).sum()) for k in range(3)],
                     "recall_true_clear": float((claim & (reg == 0)).sum() / max((reg == 0).sum(), 1)),
                     "no_target_on_hidden": float((c[reg == 2] < T_NONE).mean()) if (reg == 2).any() else float("nan"),
                     "false_high_conf_on_hidden": float((c[reg == 2] >= T_RANGE).mean()) if (reg == 2).any() else float("nan")}
    out["clear_err_mm"] = {"med": float(np.median(err[reg == 0])) if (reg == 0).any() else float("nan"), "p95": float(np.percentile(err[reg == 0], 95)) if (reg == 0).any() else float("nan")}
    judged = [r for r in out["vf_bins"] if r["n"] >= args.min_bin_n]
    out["gate_gap"] = {"bar": args.gap_bar, "n_bins_judged": len(judged), "worst_abs_gap": max((abs(r["gap"]) for r in judged), default=float("nan")),
                       "pass": bool(judged) and all(abs(r["gap"]) < args.gap_bar for r in judged),
                       "failing_bins": [f"[{r['lo']:.1f},{r['hi']:.1f}) gap {r['gap']:+.3f} n {r['n']}" for r in judged if abs(r["gap"]) >= args.gap_bar]}
    pb = out["bearing_by_regime"]["PARTIAL"]
    out["gate_bearing_partial"] = {"bar_deg": args.bearing_bar_deg, "med": pb["med"], "n": pb["n"], "pass": bool(pb["n"] > 0 and pb["med"] < args.bearing_bar_deg)}
    return out


def md_tables(name, t):
    L = [f"### {name} -- n {t['n']} (CLEAR / PARTIAL / HIDDEN {t['n_by_regime']})\n",
         "c_hat vs TRUE vf (10 bins over vf; gap = mean c_hat - mean vf; judged where n >= %d):\n" % args.min_bin_n,
         "| vf bin | n | mean vf | mean c_hat | gap | frac claim (>= 0.90) | frac correct 10 mm |", "|---|---|---|---|---|---|---|"]
    for r in t["vf_bins"]:
        L.append(f"| [{r['lo']:.1f}, {r['hi']:.1f}{']' if r['hi'] >= 1.0 else ')'} | {r['n']} | " + (f"{r['mean_vf']:.3f} | {r['mean_c_hat']:.3f} | {r['gap']:+.3f} | {r['frac_claim']:.3f} | {r['frac_correct']:.3f} |" if r["n"] else "- | - | - | - | - |"))
    L += ["", "STEP25 layout (10 bins over c_hat; correct = 3-D error <= 10 mm):\n", "| c_hat bin | n | mean c_hat | frac correct | mean vf |", "|---|---|---|---|---|"]
    for r in t["chat_bins"]:
        L.append(f"| [{r['lo']:.1f}, {r['hi']:.1f}{']' if r['hi'] >= 1.0 else ')'} | {r['n']} | " + (f"{r['mean_c_hat']:.3f} | {r['frac_correct']:.3f} | {r['mean_vf']:.3f} |" if r["n"] else "- | - | - |"))
    L += [f"\nECE {t['ece']:.4f}.\n", "Keypoint error |uv_pred - uv_star| px vs vf bin:\n", "| vf bin | n | med px | p90 px |", "|---|---|---|---|"]
    for r in t["kp_by_vf"]:
        L.append(f"| [{r['lo']:.1f}, {r['hi']:.1f}) | {r['n']} | {r['med']:.2f} | {r['p90']:.2f} |" if r["n"] else f"| [{r['lo']:.1f}, {r['hi']:.1f}) | 0 | - | - |")
    L += ["", "Bearing error by regime (deg):\n", "| regime | n | med | p95 | mean c_hat |", "|---|---|---|---|---|"]
    for k in REG:
        b = t["bearing_by_regime"][k]
        L.append(f"| {k} | {b['n']} | {b['med']:.3f} | {b['p95']:.3f} | {b['mean_c_hat']:.3f} |")
    cl = t["claims"]
    L += ["", f"Claims at T_range {cl['T_range']}: n {cl['n_claims']} (by regime {cl['claims_by_regime']}), precision at 10 mm **{cl['precision_10mm']:.4f}**, false {cl['n_false_10mm']} "
          f"(by regime {cl['false_by_regime']}), recall on CLEAR {cl['recall_true_clear']:.3f}; no-target (c_hat < {T_NONE}) on HIDDEN {cl['no_target_on_hidden']:.3f}, "
          f"false high-confidence on HIDDEN {cl['false_high_conf_on_hidden']:.4f}. CLEAR 3-D error med / p95 {t['clear_err_mm']['med']:.2f} / {t['clear_err_mm']['p95']:.2f} mm.\n",
          f"Gates: |gap| < {t['gate_gap']['bar']} on {t['gate_gap']['n_bins_judged']} judged bins -> **{'PASS' if t['gate_gap']['pass'] else 'FAIL'}** (worst {t['gate_gap']['worst_abs_gap']:.3f}"
          + (f"; failing: {'; '.join(t['gate_gap']['failing_bins'])}" if t["gate_gap"]["failing_bins"] else "") + f"); PARTIAL bearing median {t['gate_bearing_partial']['med']:.3f} deg "
          f"(n {t['gate_bearing_partial']['n']}) < {t['gate_bearing_partial']['bar_deg']} -> **{'PASS' if t['gate_bearing_partial']['pass'] else 'FAIL'}**.\n"]
    return L


def spotcheck(name, D, fr, out_dir):
    import imageio.v3 as iio
    od = out_dir / "spotcheck" / name; od.mkdir(parents=True, exist_ok=True)
    idx = fr["idx"]; reg = fr["regime"]
    per = max(1, args.spotcheck // 3)
    rng = np.random.default_rng(0)
    pick = []
    for k in range(3):
        cand = np.nonzero(reg == k)[0]
        rng.shuffle(cand)
        pick += [int(i) for i in cand[:per]]
    rest = [i for i in rng.permutation(len(idx)) if int(i) not in pick]
    pick += [int(i) for i in rest[: max(0, args.spotcheck - len(pick))]]
    pick = pick[: args.spotcheck]

    def mark(img, x, y, col, k=6, r=8, t=1):
        Hh, Ww = img.shape[:2]
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        for dd in range(-r, r + 1):
            for tt in range(-t, t + 1):
                for (a, b) in ((int(y * k) + dd, int(x * k) + tt), (int(y * k) + tt, int(x * k) + dd)):
                    if 0 <= a < Hh and 0 <= b < Ww:
                        img[a, b] = col
    rows = []
    for j in pick:
        i = int(idx[j])
        img = np.kron(D.z["rgb"][i], np.ones((6, 6, 1), np.uint8))
        mark(img, D.UV[i, 0], D.UV[i, 1], np.array([255, 255, 255], np.uint8))
        mark(img, fr["u"][j], fr["v"][j], np.array([255, 215, 0], np.uint8))
        claimed = bool(fr["c_hat"][j] >= T_RANGE)
        row = {"frame": i, "regime": REG[int(reg[j])], "vf": float(fr["vf"][j]), "range_m": float(fr["range_m"][j]), "err_mm": float(fr["err_mm"][j]), "c_hat": float(fr["c_hat"][j]),
               "bearing_deg": float(fr["bearing_deg"][j]), "kp_px": float(fr["kp_px"][j]), "claim": "CLAIMED" if claimed else "WITHHELD", "no_target": bool(fr["c_hat"][j] < T_NONE)}
        row["png"] = f"{row['regime']}_frame{i:04d}_vf{row['vf']:.2f}_c{row['c_hat']:.2f}_{row['claim']}.png"
        iio.imwrite(od / row["png"], img)
        rows.append(row)
    return od, rows


def main():
    net = load_student()
    args.out.mkdir(parents=True, exist_ok=True)
    sets = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.set]
    summary = {"ckpt": str(args.ckpt), "T_range": T_RANGE, "T_none": T_NONE, "err_bar_mm": ERR_BAR, "gap_bar": args.gap_bar, "bearing_bar_deg": args.bearing_bar_deg, "sets": {}}
    L = [f"# AP-0 -- the frozen student under leaves\n", f"Student `{args.ckpt.name}`; T_range {T_RANGE}, T_none {T_NONE}, correct = 3-D error <= {ERR_BAR} mm.\n"]
    # the reference: pilot TEST split, < 1.0 m
    Dp = pc.p4.Data(str(args.pilot))
    te = Dp.where("test"); te = te[np.linalg.norm(Dp.PC[te], axis=-1) < pc.NEAR_M]
    frp = score(net, Dp, te); tp = tables(frp)
    summary["sets"]["pilot_test_lt1m"] = {"path": str(args.pilot), **tp}
    L += md_tables("pilot TEST split, < 1.0 m (the reference calibration; sphere occluder, LD-1-fixed labels)", tp)
    print(f"[pilot] test<1m n {tp['n']}  claims precision {tp['claims']['precision_10mm']:.4f}  worst |gap| {tp['gate_gap']['worst_abs_gap']:.3f}  PARTIAL bearing med {tp['bearing_by_regime']['PARTIAL']['med']:.3f}")
    spot_all = {}
    for name, path in sets:
        D = pc.p4.Data(str(path))
        idx = np.arange(len(D.REG))
        fr = score(net, D, idx); t = tables(fr)
        t["range_m"] = {"med": float(np.median(fr["range_m"])), "p10": float(np.percentile(fr["range_m"], 10)), "p90": float(np.percentile(fr["range_m"], 90))}
        summary["sets"][name] = {"path": str(path), **t}
        L += md_tables(f"{name} ({path})", t)
        od, rows = spotcheck(name, D, fr, args.out); spot_all[name] = {"dir": str(od), "frames": rows}
        print(f"[{name}] n {t['n']} C/P/H {t['n_by_regime']}  claims {t['claims']['n_claims']} precision {t['claims']['precision_10mm']:.4f}  worst |gap| {t['gate_gap']['worst_abs_gap']:.3f} "
              f"({'PASS' if t['gate_gap']['pass'] else 'FAIL'})  PARTIAL bearing med {t['bearing_by_regime']['PARTIAL']['med']:.3f} ({'PASS' if t['gate_bearing_partial']['pass'] else 'FAIL'})  spot-check {od}")
    # side-by-side
    L += ["## Side by side\n", "| set | n | C / P / H | claims | precision 10 mm | false by regime | recall CLEAR | CLEAR err med / p95 mm | PARTIAL bearing med / p95 | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \\|gap\\| | gap gate | bearing gate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in summary["sets"].items():
        cl = t["claims"]; pb = t["bearing_by_regime"]["PARTIAL"]
        L.append(f"| {name} | {t['n']} | {t['n_by_regime']} | {cl['n_claims']} | {cl['precision_10mm']:.4f} | {cl['false_by_regime']} | {cl['recall_true_clear']:.3f} | {t['clear_err_mm']['med']:.2f} / {t['clear_err_mm']['p95']:.2f} | "
                 f"{pb['med']:.3f} / {pb['p95']:.3f} | {t['bearing_by_regime']['HIDDEN']['mean_c_hat']:.3f} | {cl['false_high_conf_on_hidden']:.4f} | {t['ece']:.4f} | {t['gate_gap']['worst_abs_gap']:.3f} | "
                 f"{'PASS' if t['gate_gap']['pass'] else 'FAIL'} | {'PASS' if t['gate_bearing_partial']['pass'] else 'FAIL'} |")
    L += ["\n## Spot-check (GT white +, student gold +, 6x)\n"]
    for name, sp in spot_all.items():
        L += [f"**{name}** -> `{sp['dir']}`\n", "| frame | regime | vf | range m | err mm | c_hat | bearing deg | kp px | claim | png |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sp["frames"]:
            L.append(f"| {r['frame']} | {r['regime']} | {r['vf']:.2f} | {r['range_m']:.2f} | {r['err_mm']:.1f} | {r['c_hat']:.3f} | {r['bearing_deg']:.2f} | {r['kp_px']:.1f} | {r['claim']}{' NO-TARGET' if r['no_target'] else ''} | {r['png']} |")
        L.append("")
    wall = time.perf_counter() - T0
    summary["spotcheck"] = spot_all; summary["wall_clock_s"] = wall
    L.append(f"Wall-clock {wall:.0f} s.")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[L.index("## Side by side\n"):L.index("\n## Spot-check (GT white +, student gold +, 6x)\n")]))
    print(f"\nwrote {args.out}/report.md, summary.json, spotcheck/  ({wall:.0f} s)")


if __name__ == "__main__":
    main()
