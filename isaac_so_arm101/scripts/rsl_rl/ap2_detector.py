"""AP-2 (STEP51): the CLEAR detector, read on the drivers' trajectories. CPU, from ap2.npz.

The deployment candidate ((n): the student's claim run-length) is scored against the TRUE vf on every
PARTIAL-start env of every cell: when it fires while driving before the true exit (a FALSE exit: the arm
would have stopped on a PARTIAL view), at what vf, from what start vf; and after a true exit, how soon it
fires (its recall as a stop signal). Two run-lengths: 3 (the harness's) and 10 (the latch's own N).
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "p3_results/ap2"
DRIVERS = ["circle", "spiral", "cue", "cue_neg", "memory", "oracle"]
SEEDS = [12345, 12346, 12347]
BINS = [(0.10, 0.50), (0.50, 0.70), (0.70, 0.90)]


def main():
    rec = {n: {"n": 0, "false": 0, "true_exit": 0, "fired_after": [], "vf_fire": [], "start_vf_false": [], "start_vf_all": [],
               "pe_fire": [], "wl_fire": [],
               "false_by_bin": {f"{a:.1f}-{b:.1f}": [0, 0] for a, b in BINS}} for n in (3, 10)}
    per_driver = {}
    for D in DRIVERS:
        for s in SEEDS:
            d = OUT / f"{D}_A0.30_seed{s}"
            if not (d / "ap2.npz").exists():
                continue
            z = np.load(d / "ap2.npz"); j = json.load(open(d / "ap1_osc.json"))["ap2"]
            S = j.get("horizon", j["drive_steps"]); post = j["post_steps"]; i0 = int(z["ctrl_start"])
            sv = z["start_vf"]; ex = z["exit_step"]; cr = z["claim_run"]; amp = z["amp"]; vf = z["vf"]
            ad = np.load(d / "adapter.npz") if (d / "adapter.npz").exists() else None
            tw = z["target_root"] if "target_root" in z.files else None
            part = (sv > 0.10) & (sv < 0.90)
            in_hz = np.arange(cr.shape[0])[:, None] < S
            for n in (3, 10):
                r = rec[n]
                det = (cr >= n) & (amp > 0.0) & in_hz               # fired while driving, within the horizon
                fired = det.any(0); fstep = np.where(fired, det.argmax(0), -1)
                for e in np.nonzero(part)[0]:
                    r["n"] += 1; r["start_vf_all"].append(float(sv[e]))
                    truth = 0 <= ex[e] <= S
                    if fstep[e] >= 0 and (not truth or fstep[e] < ex[e]):
                        r["false"] += 1; r["vf_fire"].append(float(vf[i0 + fstep[e], e])); r["start_vf_false"].append(float(sv[e]))
                        if ad is not None:
                            k = int(fstep[e]); r["pe_fire"].append(float(ad["point_err_mm"][k, e]))
                            r["wl_fire"].append(float(np.linalg.norm(ad["p_est_root"][k:k + 10, e].mean(0) - tw[e]) * 1000.0))
                        for a, b in BINS:
                            if a <= sv[e] < b:
                                r["false_by_bin"][f"{a:.1f}-{b:.1f}"][0] += 1
                    for a, b in BINS:
                        if a <= sv[e] < b:
                            r["false_by_bin"][f"{a:.1f}-{b:.1f}"][1] += 1
                    if truth and ex[e] >= 1:
                        r["true_exit"] += 1
                        w = cr[int(ex[e]):int(ex[e]) + post, e] >= n           # after the exit the arm holds (amp 0)
                        r["fired_after"].append(int(w.argmax()) if w.any() else -1)
                key = (D, n)
                per_driver.setdefault(key, [0, 0])
                per_driver[key][0] += int(sum(1 for e in np.nonzero(part)[0] if fstep[e] >= 0 and (not (0 <= ex[e] <= S) or fstep[e] < ex[e])))
                per_driver[key][1] += int(part.sum())
    L = ["CLEAR detector = the student's claim run-length, scored on the TRUE vf over every PARTIAL-start env of every AP-2 cell "
         "(6 drivers x 3 seeds; the detector does not steer). False = fired while driving before the true exit; recall = fired "
         "within the hold window after a true exit.", "",
         "| run-length N | PARTIAL env-trajectories | **false exits** | vf at the false fire med / p10 / p90 | start vf of false-exit envs med | start vf all med | false rate by start-vf bin | student point error at the fire med / p90 (mm) | **would-be latch error med / p90 (mm), > 10 mm, > 20 mm** | true exits | detector fires after a true exit | delay med / p90 (steps) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in (3, 10):
        r = rec[n]; vf_f = np.array(r["vf_fire"]); fa = np.array(r["fired_after"]); pe = np.array(r["pe_fire"]); wl = np.array(r["wl_fire"])
        by = ", ".join(f"{k}: {v[0]}/{v[1]}" for k, v in r["false_by_bin"].items())
        pe_s = f"{np.median(pe):.1f} / {np.percentile(pe, 90):.1f}" if pe.size else "n/a"
        wl_s = f"{np.median(wl):.1f} / {np.percentile(wl, 90):.1f}, {(wl > 10).mean():.2f}, {(wl > 20).mean():.2f}" if wl.size else "n/a"
        L.append(f"| {n} | {r['n']} | **{r['false'] / max(r['n'], 1):.3f}** ({r['false']}) | "
                 f"{np.median(vf_f):.2f} / {np.percentile(vf_f, 10):.2f} / {np.percentile(vf_f, 90):.2f} | "
                 f"{np.median(r['start_vf_false']):.2f} | {np.median(r['start_vf_all']):.2f} | {by} | {pe_s} | **{wl_s}** | {r['true_exit']} | "
                 f"{(fa >= 0).mean() if fa.size else float('nan'):.3f} | {np.median(fa[fa >= 0]) if (fa >= 0).any() else float('nan'):.0f} / "
                 f"{np.percentile(fa[fa >= 0], 90) if (fa >= 0).any() else float('nan'):.0f} |")
    L += ["", "| driver | false exits N=3 | false exits N=10 |", "|---|---|---|"]
    for D in DRIVERS:
        if (D, 3) in per_driver:
            a, b = per_driver[(D, 3)]; c, _ = per_driver[(D, 10)]
            L.append(f"| {D} | {a}/{b} = {a / max(b, 1):.3f} | {c}/{b} = {c / max(b, 1):.3f} |")
    txt = "\n".join(L)
    (OUT / "detector.md").write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
