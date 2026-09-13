"""A5 cell check (PREREG 2026-09-13): the random driver's saved heading table equals the CPU generator and was consumed.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a5_check.py p3_results/phaseA/a5_random/random_seed12345 ...

Checks per cell: `phi_random` in ap2.npz == random_heading_table(seed, N, T) bit-for-bit; on driving rows (amp > 0)
the logged unit direction `dirs` (cos, sin) equals (cos phi, sin phi) of that row's table entry; scene fingerprint
equals the true-frame circle / memory cells of the same seed (so the A5 pairing is valid).
"""
import json, sys
from pathlib import Path
import numpy as np
from ap1_common import random_heading_table
from phasea_common import K1_MIXED, load_cell, cell_seed
from report_ap_paired_stats import scene_fingerprint

ok_all = True
for c in map(Path, sys.argv[1:]):
    d = load_cell(c); z = d["ap2"]; seed = cell_seed(d)
    T, N = z["vf"].shape
    tab = z["phi_random"]; ref = random_heading_table(seed, N, tab.shape[0])
    same_tab = tab.shape == ref.shape and np.array_equal(tab, ref)
    drive = z["amp"] > 0
    dirs = z["dirs"][:T]; phi = tab[:T]
    err = np.abs(dirs - np.stack([np.cos(phi), np.sin(phi)], -1)).max(-1)
    consumed = float(err[drive].max()) if drive.any() else float("nan")
    fp = scene_fingerprint(c)
    pair_ok = {drv: bool(np.array_equal(fp, scene_fingerprint(K1_MIXED / f"{drv}_seed{seed}"))) for drv in ("circle", "memory")}
    ok = same_tab and consumed < 1e-6 and all(pair_ok.values())
    ok_all &= ok
    print(json.dumps(dict(cell=str(c), seed=seed, table_shape=list(tab.shape), table_equals_generator=bool(same_tab),
                          max_dirs_vs_table_on_driving_rows=consumed, driving_rows=int(drive.sum()),
                          scenes_match_true_frame=pair_ok, PASS=bool(ok))))
print("A5 check", "PASS" if ok_all else "FAIL"); sys.exit(0 if ok_all else 1)
