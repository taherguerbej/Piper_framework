"""Feasibility check only: does the stored fk_clear reconstruct bit-exactly from stored arrays via release_gate_mask at r=0.04?
If yes, an FK-radius sweep is offline-computable; with the circle trajectory claim-independent, it is offline-EXACT for circle rows."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/isaac_so_arm101/scripts/analysis'); _argv = sys.argv; sys.argv = [_argv[0]]
import release_gate_mask as gm; sys.argv = _argv
d = Path('/mnt/data/isaac_so_arm101/p3_results/phaseC/validation/circle_seed22345')
ad = np.load(d/'adapter.npz'); pe = np.load(d/'per_env.npz')
T, N = ad['fk_clear'].shape
qL = pe['q_left'].astype(float); qR = pe['q_right'].astype(float); op = ad['opt_pos_root'].astype(float); oq = ad['opt_quat_w'].astype(float); pc = ad['point_cam'].astype(float)
md = np.empty((T, N))
for k in range(T):
    segs, _ = gm.segments_both_arms(qL[k], qR[k]); pw = op[k] + gm.qapply(oq[k], pc[k]); md[k] = gm.ray_min_dist(op[k], pw, segs).min(1)
rec = md >= 0.04; st = ad['fk_clear'].astype(bool)
print(f"reconstructed fk_clear vs stored: agree on {(rec == st).sum()} / {rec.size} rows ({100*(rec==st).mean():.4f} %); disagreements {(rec != st).sum()}")
if (rec != st).any():
    dd = md[rec != st]; print(f"   disagreeing rows have min-dist in [{dd.min():.5f}, {dd.max():.5f}] m (i.e. at the 0.04 boundary? {np.abs(dd-0.04).max() < 1e-6})")
print(f"min link-to-sightline distance over all rows: [{md.min():.4f}, {md.max():.3f}] m; rows with a link within 0.04: {(md < 0.04).sum()}; within 0.02: {(md < 0.02).sum()}; within 0.005 (ray through link): {(md < 0.005).sum()}")
