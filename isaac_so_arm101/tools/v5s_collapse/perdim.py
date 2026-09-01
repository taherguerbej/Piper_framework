import torch, glob, re, os, sys, numpy as np
run = sys.argv[1]
fs = glob.glob(os.path.join(run,'model_*.pt'))
def it(f): return int(re.search(r'model_(\d+)\.pt', f).group(1))
fs.sort(key=it)
print(f"{'iter':>6}  " + "".join(f"{'d'+str(i):>8}" for i in range(6)) + f"{'mean':>9}{'geo':>9}{'max/min':>9}")
rows=[]
for f in fs:
    d = torch.load(f, map_location='cpu', weights_only=False)
    s = d['model_state_dict']['std'].abs().numpy()
    rows.append((it(f), s))
    print(f"{it(f):>6}  " + "".join(f"{x:>8.4f}" for x in s) +
          f"{s.mean():>9.4f}{np.exp(np.log(s).mean()):>9.4f}{s.max()/s.min():>9.2f}")
