import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
p='logs/rsl_rl/dual_piper_search_v5s/2026-08-28_14-46-16'
ea=EventAccumulator(p,size_guidance={'scalars':0}); ea.Reload()
def S(t): return np.array([x.value for x in ea.Scalars(t)])
iv=S('Metrics/v5s/in_view_frac'); ns=S('Policy/mean_noise_std'); lr=S('Loss/learning_rate')
rew=S('Train/mean_reward'); vf=S('Loss/value_function'); ent=S('Loss/entropy')
seg=slice(400,1500)
def sm(x,k=15): return np.convolve(x,np.ones(k)/k,mode='valid')
a,b=sm(iv[seg]),sm(ns[seg])
print("post-peak (iters 400-1499), smoothed(15):")
print(f"  corr(in_view, mean_noise_std) = {np.corrcoef(a,b)[0,1]:+.3f}")
print(f"  corr(in_view, learning_rate)  = {np.corrcoef(a,sm(lr[seg]))[0,1]:+.3f}")
print(f"  corr(in_view, value_loss)     = {np.corrcoef(a,sm(vf[seg]))[0,1]:+.3f}")
print("  lead/lag corr(in_view[t], noise_std[t-k])  (k>0 = noise leads):")
for k in (-100,-50,-25,0,25,50,100,150):
    if k>=0: x,y=a[k:],b[:len(b)-k] if k else b
    else:    x,y=a[:len(a)+k],b[-k:]
    print(f"     k={k:>+5d}  {np.corrcoef(x,y)[0,1]:+.3f}")
print("\nlearning_rate: adaptive-schedule occupancy over iters 400-1499")
u=np.unique(np.round(lr[seg],9))
for v in sorted(u): print(f"   lr={v:.3e}  n={(np.round(lr[seg],9)==v).sum():4d}")
print(f"   min {lr[seg].min():.3e}  max {lr[seg].max():.3e}  final {lr[-1]:.3e}")
print("\nfine trace iters 1040-1260 (the non-monotonic dip):")
print("  iter   in_view  noise_std      lr    reward  ent")
for i in range(1040,1261,20):
    print(f"  {i:>5d}  {iv[i]:>7.4f}  {ns[i]:>8.4f}  {lr[i]:.2e}  {rew[i]:>7.2f}  {ent[i]:>6.3f}")
