#!/usr/bin/env python3
"""Ad-hoc first_stop_v1 scoring + paired Tango/Nam comparison for cells OUTSIDE the frozen population
(A2 A/A repeats, A4 student-frame cells, A5 random cells). Design §5. CPU only.

The frozen contract (AP_EPISODE_CONTRACT_first_stop_v1.json/.md/.freeze.json) is loaded through
load_contract, which re-verifies its SHAs; it is never edited. rescore_ap_first_stop_v1.py (bound to the
frozen population) is untouched.

  # score cells
  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_score_cells.py score DIR [DIR ...]
  # paired comparison, A minus B, seeds concatenated in the given order (fingerprint-guarded)
  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_score_cells.py pair --a A1 A2 A3 --b B1 B2 B3 [--margin 0.03] [--label ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ap_paired_stats import PairingError, mcnemar_exact_p, nam_tango_ni_test, paired_table, replicate_pooling_check, tango_score_ci
from phasea_common import OUT_ROOT, ROOT, cell_seed, load_cell, load_contract_frozen, md_table, outcomes, write_csv
from report_ap_paired_stats import scene_fingerprint

FIELDS = ("first_stop_step", "first_stop_true_vf", "first_true_clear_step", "first_correct_stop_step", "termination_step",
          "termination_reason", "true_clear_before_or_at_termination", "correct_stop_at_150", "correct_stop_at_300",
          "true_clear_at_150", "true_clear_at_300")


def score(cell: Path, contract) -> dict:
    """Writes OUTSIDE the cell (p3_results/phaseA/scores/<cell>/): a cell directory is evidence and is never written to."""
    d = load_cell(cell)
    outs = outcomes(d, contract)
    rows = [{"cell": cell.name, "scene_seed": cell_seed(d), "env_id": e, **o.to_dict()} for e, o in enumerate(outs)]
    odir = OUT_ROOT / "scores" / cell.name
    odir.mkdir(parents=True, exist_ok=True)
    write_csv(odir / "first_stop_v1_per_env.csv", rows, ["cell", "scene_seed", "env_id", *FIELDS])
    summ = {"cell": str(cell.relative_to(ROOT)) if cell.is_relative_to(ROOT) else str(cell), "n": len(outs),
            "correct_stop_at_300": int(sum(o.correct_stop_at_300 for o in outs)),
            "true_clear_at_300": int(sum(o.true_clear_at_300 for o in outs)),
            "false_stop": int(sum(o.termination_reason == "FALSE_STOP" for o in outs)),
            "timeout": int(sum(o.termination_reason == "TIMEOUT" for o in outs)),
            "correct_stop_at_150": int(sum(o.correct_stop_at_150 for o in outs))}
    (odir / "first_stop_v1_summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def vec(cell: Path, contract, key="correct_stop_at_300") -> np.ndarray:
    return np.array([getattr(o, key) for o in outcomes(load_cell(cell), contract)], dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("cells", nargs="+")
    p = sub.add_parser("pair"); p.add_argument("--a", nargs="+", required=True); p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--margin", type=float, default=0.03); p.add_argument("--label", default="A-B"); p.add_argument("--out", default=None)
    p.add_argument("--allow-repeats", action="store_true",
                   help="A/A use only: the sides may repeat the same scenes; the replicate_pooling_check is printed and the "
                        "Tango interval is NOT a 384-scene interval (STEP71 §4.2). Default: duplicate scenes within a side abort.")
    args = ap.parse_args()
    contract = load_contract_frozen()
    if args.cmd == "score":
        for c in args.cells:
            print(json.dumps(score(Path(c), contract)))
        return
    A = [Path(c) for c in args.a]; B = [Path(c) for c in args.b]
    if len(A) != len(B):
        raise SystemExit("A and B must list the same number of cells, in matching seed order")
    md = [f"# paired first_stop_v1 comparison: {args.label}", ""]
    tab = []
    for key in ("correct_stop_at_300", "true_clear_at_300", "correct_stop_at_150"):
        va = np.concatenate([vec(c, contract, key) for c in A]); vb = np.concatenate([vec(c, contract, key) for c in B])
        ka = np.concatenate([scene_fingerprint(c) for c in A]); kb = np.concatenate([scene_fingerprint(c) for c in B])
        for side, kk in (("A", ka), ("B", kb)):
            dup = kk.size - np.unique(kk).size
            if dup and not args.allow_repeats:
                raise PairingError(f"{dup} duplicate scenes within side {side}: repeat runs of the same scenes are not independent "
                                   "pairs (STEP71 §4.2) -- compare each repeat separately, or pass --allow-repeats for an A/A read-out")
            if dup and key == "correct_stop_at_300":
                n_runs = kk.size // np.unique(kk).size
                print(f"[repeats] side {side}: {np.unique(kk).size} distinct scenes x {n_runs} runs; "
                      f"{json.dumps(replicate_pooling_check(n_runs, int(np.unique(kk).size)))}")
        t = paired_table(va, vb, ka, kb)            # raises PairingError if the scenes differ
        lo, hi = tango_score_ci(t.b, t.c, t.n)
        ni = nam_tango_ni_test(t.b, t.c, t.n, args.margin)
        assert ni["interval_agrees"], (key, ni)
        tab.append([key, t.n, t.b, t.c, t.net_envs, 100 * t.delta_hat, 100 * lo, 100 * hi, mcnemar_exact_p(t.b, t.c),
                    ni["p_value"], "yes" if ni["non_inferior"] else "no"])
    md.append(md_table(["endpoint", "n", "A-only", "B-only", "net envs", "delta pp", "Tango lo", "Tango hi", "exact p",
                        f"NI p (M={args.margin})", "non-inferior"], tab))
    md.append(""); md.append("A = " + ", ".join(str(c) for c in A)); md.append("B = " + ", ".join(str(c) for c in B))
    print("\n".join(md))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
