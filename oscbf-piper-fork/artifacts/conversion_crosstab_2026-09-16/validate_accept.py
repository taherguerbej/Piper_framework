"""Validate the reconstructed accept predicate against the harness's own stops.
If accept = claim AND 0.9<=vf_hat<=1.036 is the right reconstruction, then at every real stop k the run of
consecutive accept ending at k must be >= HOLD (10), and ap2.claim_run[k] should agree with it."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); HOLD=10; LO,HI=0.9,1.036; B=300
cells = {'circle': I/'phaseC/validation/circle_seed22345',
         'hat_W30': I/'tier1_memory_hat_2026-09-16/hat_W30_seed22345',
         'rl_seed1': I/'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed22345'}
for name, d in cells.items():
    a=np.load(d/'ap2.npz'); ad=np.load(d/'adapter.npz')
    ex=a['exited'][:B+1]; cr=a['claim_run'][:B+1]; vh=ad['vf_hat'][:B+1]; cl=ad['claim'][:B+1]
    acc = cl & (vh>=LO) & (vh<=HI)
    run=np.zeros_like(acc,dtype=int)
    for k in range(acc.shape[0]):
        run[k]=np.where(acc[k], (run[k-1]+1 if k else 1), 0)
    ok=bad=0; crs=[]; runs=[]
    for e in range(ex.shape[1]):
        idx=np.flatnonzero(ex[:,e])
        if not idx.size: continue
        k=int(idx[0]); crs.append(int(cr[k,e])); runs.append(int(run[k,e]))
        if run[k,e]>=HOLD: ok+=1
        else: bad+=1
    print(f"{name:10s} stops={ok+bad:3d}  accept_run>=10 at stop: {ok:3d}  BELOW 10: {bad:3d}  "
          f"| my run at stop p50={np.median(runs):.0f} min={min(runs)}  | harness claim_run at stop p50={np.median(crs):.0f} min={min(crs)}")
