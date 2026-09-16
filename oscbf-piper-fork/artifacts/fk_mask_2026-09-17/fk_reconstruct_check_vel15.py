"""FK_MASK_PREREG amendment 1 §3: fk_clear must reconstruct bit-exactly at r = 0.04 on the vel15 cells before any radius is evaluated.
Also stores d_link (link-to-sightline distance) per decision for the sweep, in the artifacts dir (the result roots are read-only)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/isaac_so_arm101/scripts/analysis'); _argv = sys.argv; sys.argv = [_argv[0]]
import release_gate_mask as gm; sys.argv = _argv
I = Path('/mnt/data/isaac_so_arm101/p3_results'); OUT = Path('/mnt/data/oscbf-piper-fork/artifacts/fk_mask_2026-09-17/dlink'); OUT.mkdir(exist_ok=True)
CELLS = [(root, f'{d}_seed{s}') for root in ('vel15_comparators_2026-09-16', 'vel15_aa_2026-09-16') for d in ('circle', 'random') for s in (22345, 22346, 22347)]
ok = True
for root, cell in CELLS:
    d = I/root/cell; ad = np.load(d/'adapter.npz'); pe = np.load(d/'per_env.npz'); T, N = ad['fk_clear'].shape
    qL = pe['q_left'].astype(float); qR = pe['q_right'].astype(float); op = ad['opt_pos_root'].astype(float); oq = ad['opt_quat_w'].astype(float); pc = ad['point_cam'].astype(float)
    md = np.empty((T, N))
    for k in range(T):
        segs, _ = gm.segments_both_arms(qL[k], qR[k]); pw = op[k] + gm.qapply(oq[k], pc[k]); md[k] = gm.ray_min_dist(op[k], pw, segs).min(1)
    rec = md >= 0.04; st = ad['fk_clear'].astype(bool); dis = int((rec != st).sum()); ok &= dis == 0
    np.save(OUT/f'{root}__{cell}.npy', md.astype(np.float32))
    print(f"{root}/{cell}: agree {(rec == st).sum()}/{rec.size}  disagreements {dis} | d_link < 0.04: {(md < 0.04).sum()}  < 0.02: {(md < 0.02).sum()}  < 0.005: {(md < 0.005).sum()}")
print("RECONSTRUCTION", "BIT-EXACT on all 12 cells" if ok else "MISMATCH — stop")
