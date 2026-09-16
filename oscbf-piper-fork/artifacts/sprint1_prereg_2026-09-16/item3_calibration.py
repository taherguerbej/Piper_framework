"""Item 3 calibration (document-side only): per-100-iteration CORRECT_STOP fraction on the five wd1_wt0 curves,
the block-to-block noise they exhibit, and where a plateau rule (K, delta) would have fired on each.
These curves are all FLAT from ~it 200, so they can calibrate the rule's FALSE-FIRE rate on noise only;
its miss rate on a rising curve is unmeasured here (stated in the prereg)."""
import json, numpy as np
from pathlib import Path
P = Path('/mnt/data/isaac_so_arm101/p3_results/phaseD')
CURVES = {'old_s0': P/'grid_e0/wd1_wt0_seed0/train', 'old_s1': P/'grid_e0/wd1_wt0_seed1/train',
          'new_s2': P/'grid_e0_vfwindow_20260914/wd1_wt0_seed2/train', 'new_s0': P/'grid_e0_vfwindow_20260914/wd1_wt0_seed0/train',
          'new_s1': P/'grid_e0_vfwindow_20260914/wd1_wt0_seed1/train'}
NB = 20   # 2000 iterations / 100
out = {}
print(f"{'curve':8s} iters  steps/it  eps/block  " + " ".join(f"b{i:02d}" for i in range(NB)))
for name, d in CURVES.items():
    summ = json.loads((d/'summary.json').read_text()); iters = summ['iters']
    ep = np.genfromtxt(d/'episodes.csv', delimiter=',', dtype=None, encoding='utf-8', names=['step','env','bucket','k','start_vf','end_vf'])
    spi = ep['step'].max() / iters
    blk = np.minimum((ep['step'] / (spi * 100)).astype(int), NB-1)
    A = np.array([(ep['bucket'][blk == b] == 'CORRECT_STOP').mean() for b in range(NB)])
    n = np.array([(blk == b).sum() for b in range(NB)])
    out[name] = dict(iters=int(iters), steps_per_iter=float(spi), A=A.tolist(), n=n.tolist())
    print(f"{name:8s} {iters:5d}  {spi:7.1f}  {int(np.median(n)):8d}  " + " ".join(f"{a:.3f}"[1:] for a in A))
print("\nblock-to-block noise on the flat region (blocks 2..19): per-curve std of A, and pooled")
diffs = []
for name, r in out.items():
    A = np.array(r['A'])[2:]; sd = A.std(ddof=1); diffs.append(np.diff(A))
    print(f"  {name:8s} std {sd:.4f}   max|diff| {np.abs(np.diff(A)).max():.4f}   binomial SE at n={int(np.median(r['n']))}: {np.sqrt(0.37*0.63/np.median(r['n'])):.4f}")
diffs = np.concatenate(diffs); print(f"  pooled |block diff| p50 {np.median(np.abs(diffs)):.4f}  p90 {np.percentile(np.abs(diffs),90):.4f}  p95 {np.percentile(np.abs(diffs),95):.4f}  max {np.abs(diffs).max():.4f}")

print("\nWhere the plateau rule fires. Rule: at block b (end of iteration 100(b+1)), with b+1 >= 3 (floor 300),")
print("fire if max(A[b-K+1..b]) - min(A[b-K+1..b]) <= delta  [the last K blocks lie within a band of width delta]")
print("and A[b] - A[b-K] <= delta  [no net rise over K blocks].  Reported: fired iteration, and A(final quarter) - A(at fire).")
print(f"{'(K,delta)':12s} " + " ".join(f"{n:>14s}" for n in out) + "   never-fires")
table = {}
for K in (2, 3, 4, 5):
    for delta in (0.01, 0.02, 0.03, 0.04):
        row = []; nf = 0
        for name, r in out.items():
            A = np.array(r['A']); fired = None
            for b in range(max(K, 2), NB):
                w = A[b-K+1:b+1]
                if (w.max() - w.min() <= delta) and (A[b] - A[b-K] <= delta):
                    fired = b; break
            if fired is None: nf += 1; row.append("     no-fire ")
            else:
                gain = A[15:].mean() - A[fired]
                row.append(f"it{100*(fired+1):5d} {gain:+.3f}")
        table[f"K{K}_d{delta}"] = row
        print(f"K={K} d={delta:.2f}   " + " ".join(f"{x:>14s}" for x in row) + f"   {nf}")
json.dump(dict(curves=out, table=table), open('/mnt/data/oscbf-piper-fork/artifacts/sprint1_prereg_2026-09-16/item3_calibration.json','w'), indent=1)
