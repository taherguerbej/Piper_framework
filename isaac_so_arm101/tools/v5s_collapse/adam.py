import torch, glob, re, os, sys, numpy as np
# Adam state for the `std` parameter (param index 0). ratio = m/sqrt(v) in [-1,1]:
# the fraction of the full learning-rate step actually taken. |ratio|->1 means a
# perfectly consistent one-signed gradient (nothing opposing it); ->0 means the
# gradient is noise-dominated / balanced by an opposing force.
# loss = surrogate + vf - c_ent*entropy, and dEntropy/dSigma > 0, so the entropy
# bonus contributes a NEGATIVE gradient => negative ratio == sigma being pushed UP.
for run in sys.argv[1:]:
    fs = sorted(glob.glob(os.path.join(run,'model_*.pt')), key=lambda f:int(re.search(r'_(\d+)\.',f).group(1)))
    print(f"\n#### {'/'.join(run.rstrip('/').split('/')[-2:])}")
    print(f"{'iter':>6}  " + "".join(f"{'d'+str(i):>8}" for i in range(6)) + "     <- Adam m/sqrt(v) for std")
    for f in fs[::4]+[fs[-1]]:
        it=int(re.search(r'_(\d+)\.',f).group(1))
        d=torch.load(f,map_location='cpu',weights_only=False)
        st=d['optimizer_state_dict']['state'][0]
        m=st['exp_avg'].numpy(); v=st['exp_avg_sq'].numpy()
        r=m/(np.sqrt(v)+1e-8)
        print(f"{it:>6}  " + "".join(f"{x:>8.3f}" for x in r))
