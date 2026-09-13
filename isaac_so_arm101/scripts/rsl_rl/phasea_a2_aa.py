"""A2 A/A read-out (PREREG_phaseA_cells_2026-09-13.md): three repeats of memory / seed 12345 on k1_mixed. CPU only.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a2_aa.py [--cells ...] [--base p3_results/stage0b/k1_mixed/memory_seed12345]

Per PAIR of runs (never pooled, STEP71 §4.2):
  paired 2x2 on correct-stop@300 and true-CLEAR@300, Tango 95 %, exact McNemar p;
  zero_event_upper_bound(128) when the pair has 0 discordant scenes;
  array-level differences as STEP71 §4.1 reported them: max|d vf|, max|d p_cam| (mm), true_exit_step identical?,
  number of envs whose first_stop_step moved and the largest move; whether the pair is BIT-IDENTICAL (STEP71's rep1==rep2 trap).
The pre-existing k1_mixed memory_seed12345 cell is a fourth launch of the same scenes; it is reported as supplementary
pairs (labelled base-*), not as one of the three pre-registered repeats.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ap_paired_stats import mcnemar_exact_p, paired_table, tango_score_ci, zero_event_upper_bound
from phasea_common import OUT_ROOT, ROOT, load_cell, load_contract_frozen, md_table, outcomes
from report_ap_paired_stats import scene_fingerprint

ENDPOINTS = ("correct_stop_at_300", "true_clear_at_300")


def rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def load(cell: Path, contract) -> dict:
    d = load_cell(cell)
    outs = outcomes(d, contract)
    return dict(name=cell.name, path=rel(cell), d=d, fp=scene_fingerprint(cell), outs=outs,
                **{k: np.array([getattr(o, k) for o in outs], dtype=bool) for k in ENDPOINTS},
                first_stop=np.array([o.first_stop_step if o.first_stop_step is not None else -1 for o in outs]))


def array_diffs(x: dict, y: dict) -> dict:
    zx, zy = x["d"]["ap2"], y["d"]["ap2"]
    ax, ay = x["d"]["adapter"], y["d"]["adapter"]
    diff_ap2 = [k for k in zx.files if k in zy.files and not np.array_equal(zx[k], zy[k])]
    diff_ad = [k for k in ax.files if k in ay.files and not np.array_equal(ax[k], ay[k])]
    moved = x["first_stop"] != y["first_stop"]
    return dict(
        ap2_arrays_differ=len(diff_ap2), ap2_arrays_total=len(zx.files),
        adapter_arrays_differ=len(diff_ad), adapter_arrays_total=len(ax.files),
        bit_identical=(len(diff_ap2) + len(diff_ad)) == 0,
        vf_identical=bool(np.array_equal(zx["vf"], zy["vf"])),
        max_abs_dvf=float(np.abs(zx["vf"] - zy["vf"]).max()),
        max_abs_dp_cam_mm=float(1e3 * np.linalg.norm(zx["p_cam"] - zy["p_cam"], axis=-1).max()),
        true_exit_step_identical=bool(np.array_equal(zx["true_exit_step"], zy["true_exit_step"])),
        n_first_stop_moved=int(moved.sum()),
        max_first_stop_move=int(np.abs(x["first_stop"] - y["first_stop"])[moved].max()) if moved.any() else 0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=[str(OUT_ROOT / "a2_aa" / f"memory_seed12345_rep{r}") for r in (1, 2, 3)])
    ap.add_argument("--base", default=str(ROOT / "p3_results/stage0b/k1_mixed/memory_seed12345"))
    ap.add_argument("--out", default=str(OUT_ROOT / "A2"))
    args = ap.parse_args()
    contract = load_contract_frozen()
    reps = [load(Path(c), contract) for c in args.cells]
    base = load(Path(args.base), contract) if args.base and Path(args.base, "ap1_osc.json").exists() else None

    # same scenes, same order, in every run (start_state byte-identity is what the fingerprint hashes)
    for r in reps + ([base] if base else []):
        if not np.array_equal(r["fp"], reps[0]["fp"]):
            raise SystemExit(f"{r['name']}: scene fingerprints differ from {reps[0]['name']} -- not an A/A")
    n_scenes = int(np.unique(reps[0]["fp"]).size)

    pool = Path(args.cells[0]).resolve().parent.name
    md = [f"# A2 — A/A, memory seed 12345, repeats under {pool} (PREREG 2026-09-13)", "",
          f"runs: {', '.join(r['path'] for r in reps)}" + (f"; supplementary base: {base['path']}" if base else ""),
          f"distinct scenes per run: {n_scenes}", ""]
    md.append("## per-run totals")
    md.append(md_table(["run", *ENDPOINTS, "n_stopped"],
                       [[r["name"], int(r[ENDPOINTS[0]].sum()), int(r[ENDPOINTS[1]].sum()), int((r["first_stop"] >= 0).sum())]
                        for r in reps + ([base] if base else [])]))
    md.append("")

    pairs = list(itertools.combinations(range(len(reps)), 2))
    rows, summary = [], {"runs": [r["path"] for r in reps], "base": base["path"] if base else None, "n_scenes": n_scenes,
                         "pairs": []}
    labelled = [(f"{reps[i]['name']}-{reps[j]['name']}", reps[i], reps[j], "prereg") for i, j in pairs]
    if base:
        labelled += [(f"base-{r['name']}", base, r, "supplementary") for r in reps]
    for label, x, y, kind in labelled:
        rec = {"pair": label, "kind": kind, "arrays": array_diffs(x, y), "endpoints": {}}
        for key in ENDPOINTS:
            t = paired_table(x[key], y[key], x["fp"], y["fp"])
            lo, hi = tango_score_ci(t.b, t.c, t.n)
            e = dict(n=t.n, a_only=t.b, b_only=t.c, net=t.net_envs, delta_pp=100 * t.delta_hat, tango_lo_pp=100 * lo,
                     tango_hi_pp=100 * hi, exact_p=mcnemar_exact_p(t.b, t.c))
            if t.b + t.c == 0:
                e["zero_event_upper_bound"] = zero_event_upper_bound(t.n)
            rec["endpoints"][key] = e
            rows.append([label, kind, key, t.n, t.b, t.c, t.net_envs, f"{100 * t.delta_hat:+.3f}", f"{100 * lo:+.3f}",
                         f"{100 * hi:+.3f}", f"{mcnemar_exact_p(t.b, t.c):.3g}",
                         f"{100 * e['zero_event_upper_bound']['exact_one_sided_upper']:.3f}" if t.b + t.c == 0 else "-"])
        summary["pairs"].append(rec)

    md.append("## paired outcomes per pair (Tango 95 %; flip-prob upper bound only when 0 discordant)")
    md.append(md_table(["pair", "kind", "endpoint", "n", "A-only", "B-only", "net", "delta pp", "Tango lo", "Tango hi",
                        "exact p", "flip p upper %"], rows))
    md.append("")
    md.append("## array-level differences per pair (STEP71 §4.1 read-out)")
    arows = []
    for rec in summary["pairs"]:
        a = rec["arrays"]
        arows.append([rec["pair"], f"{a['ap2_arrays_differ']}/{a['ap2_arrays_total']}",
                      f"{a['adapter_arrays_differ']}/{a['adapter_arrays_total']}", "YES" if a["bit_identical"] else "no",
                      "YES" if a["vf_identical"] else "no", f"{a['max_abs_dvf']:.4f}", f"{a['max_abs_dp_cam_mm']:.2f}", "yes" if a["true_exit_step_identical"] else "NO",
                      a["n_first_stop_moved"], a["max_first_stop_move"]])
    md.append(md_table(["pair", "ap2 arrays differ", "adapter arrays differ", "bit-identical", "vf identical", "max|dvf|", "max|dp_cam| mm",
                        "true_exit_step same", "envs first-stop moved", "max move (steps)"], arows))
    md.append("")
    pre = [r for r in summary["pairs"] if r["kind"] == "prereg"]
    lo_band = min(r["endpoints"]["correct_stop_at_300"]["tango_lo_pp"] for r in pre)
    hi_band = max(r["endpoints"]["correct_stop_at_300"]["tango_hi_pp"] for r in pre)
    n_bitid = sum(r["arrays"]["vf_identical"] for r in pre)
    md.append(f"## read-out\n\n- A/A band on correct-stop@300, envelope of the three pre-registered pairwise Tango "
              f"intervals: **[{lo_band:+.3f}, {hi_band:+.3f}] pp** (each interval is a {n_scenes}-scene interval; never pooled).")
    md.append(f"- pairs with bit-identical `vf` among the three repeats: {n_bitid} (STEP71 found rep1 == rep2 in `vf` on k1_direct; "
              f"{'the same non-exchangeability recurs here' if n_bitid else 'no two repeats share vf here'}).")
    summary["band_correct_stop_pp"] = [lo_band, hi_band]
    summary["n_vf_identical_prereg_pairs"] = n_bitid
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md)); print(f"\nwrote {rel(out)}/REPORT.md, summary.json")


if __name__ == "__main__":
    main()
