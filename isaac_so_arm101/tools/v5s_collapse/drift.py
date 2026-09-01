import torch, glob, re, os, sys, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run=sys.argv[1]; lo,hi=int(sys.argv[2]),int(sys.argv[3])
ea=EventAccumulator(run,size_guidance={'scalars':0}); ea.Reload()
lr=np.array([x.value for x in ea.Scalars('Loss/learning_rate')])
fs=sorted(glob.glob(os.path.join(run,'model_*.pt')),key=lambda f:int(re.search(r'_(\d+)\.',f).group(1)))
it=np.array([int(re.search(r'_(\d+)\.',f).group(1)) for f in fs])
sig=np.array([torch.load(f,map_location='cpu',weights_only=False)['model_state_dict']['std'].abs().numpy() for f in fs])
m=(it>=lo)&(it<=hi); I,S=it[m],sig[m]
budget=20*lr[lo:hi].sum()   # 5 epochs x 4 minibatches = 20 Adam steps/iter, each up to lr
print(f"#### {'/'.join(run.rstrip('/').split('/')[-2:])}   iters {lo}-{hi}")
print(f"full-Adam-step displacement budget over the window = {budget:.3f}")
print(f"{'dim':>4}{'sigma_lo':>10}{'sigma_hi':>10}{'net d':>9}{'frac of budget':>16}")
for i in range(S.shape[1]):
    d=S[-1,i]-S[0,i]
    print(f"{i:>4}{S[0,i]:>10.4f}{S[-1,i]:>10.4f}{d:>+9.4f}{d/budget:>+16.4f}")
# growth-law discrimination on the runaway dim
j=int(np.argmax(S[-1]))
t=I-I[0]; y=S[:,j]
lin=np.polyfit(t,y,1); r_lin=1-np.sum((y-np.polyval(lin,t))**2)/np.sum((y-y.mean())**2)
# SGD prediction: sigma^2 = sigma0^2 + c*t  ->  y = sqrt(a + b t)
A=np.vstack([np.ones_like(t),t]).T; coef,*_=np.linalg.lstsq(A,y**2,rcond=None)
pred=np.sqrt(np.maximum(coef[0]+coef[1]*t,1e-9))
r_sqrt=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
print(f"\nrunaway dim d{j}: growth-law fit")
print(f"   LINEAR  (Adam: step ~ lr, independent of sigma)   R^2 = {r_lin:.4f}   slope {lin[0]*100:+.4f}/100 iters")
print(f"   SQRT    (plain SGD: dsigma/dt ~ c_ent/sigma)      R^2 = {r_sqrt:.4f}")
