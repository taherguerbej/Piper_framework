import numpy as np, sys
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS=[22345,22346,22347]; B=300; LO,HI=0.9,1.036
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}', 'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}', 'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}', 'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}', 'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
print(f"{'row':9s} {'seed':>5s} {'env':>3s} {'actual k1':>9s} {'replay k':>8s}  accept rows around k1 (row index: 1=hot)   ctrl_start  start_vf  vf_hat[0..3]")
for name,f in ROWS.items():
    for s in SEEDS:
        d=f(s); a=np.load(d/'ap2.npz'); ad=np.load(d/'adapter.npz'); ss=np.load(d/'start_state.npz')
        ex=a['exited'][:B+1]; k1=np.where(ex.any(0),ex.argmax(0),-1)
        vh=ad['vf_hat'].astype(float); acc=ad['claim'].astype(bool)&np.isfinite(vh)&(vh>=LO)&(vh<=HI)
        run=np.zeros(acc.shape,int)
        for k in range(acc.shape[0]): run[k]=np.where(acc[k],(run[k-1]+1 if k else 1),0)
        hold=(run>=10)[:B]; j=np.where(hold.any(0),hold.argmax(0),-1); kp=np.where(j>=0,j+1,-1)
        for e in np.flatnonzero(kp!=k1):
            k=k1[e]; lo=max(0,k-12); hi=min(B,k+2)
            print(f"{name:9s} {s:5d} {e:3d} {k:9d} {kp[e]:8d}  rows[{lo}:{hi}] " + "".join(str(int(x)) for x in acc[lo:hi,e]) + f"   {int(a['ctrl_start'])}  {ss['vf'][e]:.3f}  " + " ".join(f"{v:.2f}" for v in vh[:4,e]))
