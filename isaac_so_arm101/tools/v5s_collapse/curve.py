import sys, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for p in sys.argv[1:]:
    ea = EventAccumulator(p, size_guidance={'scalars':0}); ea.Reload()
    tags = ea.Tags()['scalars']
    print(f"\n#### {p.split('/')[-2]}/{p.split('/')[-1]}")
    key = [t for t in tags if t in ('Train/mean_reward',)] 
    prim = [t for t in tags if 'in_view_frac' in t or 'position_error' in t or 'success' in t]
    show = key + sorted(prim) + ['Policy/mean_noise_std']
    steps = np.array([x.step for x in ea.Scalars('Train/mean_reward')])
    marks = [50,100,200,300,400,500,600,800,1000,1200,1400,int(steps[-1])]
    idx = [int(np.argmin(np.abs(steps-m))) for m in marks]
    print("metric".ljust(38)+"".join(f"{steps[i]:>9d}" for i in idx))
    for t in show:
        if t not in tags: continue
        v = np.array([x.value for x in ea.Scalars(t)])
        pk = int(np.argmax(v))
        print(t.ljust(38)+"".join(f"{v[i]:>9.4g}" for i in idx)+f"   | peak {v[pk]:.4g}@{steps[pk]}")
