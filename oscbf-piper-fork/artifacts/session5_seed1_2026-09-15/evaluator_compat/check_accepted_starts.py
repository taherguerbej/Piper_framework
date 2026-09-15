"""Supplement STEP92: check accepted s0, omitted by its post-transition pose audit."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ISAAC = Path('/mnt/data/isaac_so_arm101')
sys.path.insert(0, str(ISAAC/'scripts/rsl_rl'))
import ap1_common as C

chain = C.LeftChain('cpu')
cube = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)], dtype=torch.float64)
cam = tuple(x*4 for x in C.CAM1)
fx, fy, cx, cy, width, height, pad = cam
cap = 2*pad+max(width,height)
cells = sorted((ISAAC/'p3_results/phaseC/validation').glob('circle_seed2234[567]'))
cells += sorted((ISAAC/'p3_results/stage0b/k1_mixed').glob('*_seed1234[567]'))
assert len(cells)==12
rows = []
for cell in cells:
    with np.load(cell/'start_state.npz') as s, np.load(cell/'ap2.npz') as z, np.load(cell/'per_env.npz') as p:
        target = torch.from_numpy(z['target_root'].astype(float))
        def in_camera(q):
            T, _, _ = chain.forward(torch.from_numpy(q.astype(float)))
            return (T[:,:3,:3].transpose(1,2) @ (target-T[:,:3,3])[...,None])[...,0]
        # Check the reconstructed frame against an actual logged post-step pose.
        err = float((in_camera(p['q_left'][0]) - torch.from_numpy(z['p_cam'][0].astype(float))).abs().max())
        # Isaac pose/joints are float32. Allow 10 micrometres for this frame sanity
        # check; the accepted windows must remain thousands of pixels below the cap.
        if err > 1e-5:
            raise ValueError(f'Frame reconstruction mismatch {cell}: {err}')
        pc = in_camera(s['left_q'])
        corners = pc[:,None] + C.R_T*cube[None]
        u = corners[...,0]/corners[...,2].clamp(min=1e-6)*fx+cx
        v = corners[...,1]/corners[...,2].clamp(min=1e-6)*fy+cy
        side = torch.maximum(u.max(1).values.ceil()-u.min(1).values.floor()+3,
                             v.max(1).values.ceil()-v.min(1).values.floor()+3)
        side = torch.where(pc[:,2]>C.R_T,side,torch.ones_like(side))
        over = int((side>cap).sum())
        rows.append({'cell':str(cell),'n':len(pc),'over_cap':over,'max_side':float(side.max()),
                     'post_pose_frame_max_error_m':err,
                     'start_state_sha256':hashlib.sha256((cell/'start_state.npz').read_bytes()).hexdigest()})
        if over:
            raise ValueError(f'Accepted starts need explicit evaluator comparison: {cell}')
out = Path(__file__).with_name('accepted_starts.json')
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps({'cap':cap,'rows':rows},indent=2)+'\n')
print(f'PASS: {sum(r["n"] for r in rows)} accepted starts, zero over-cap; max side {max(r["max_side"] for r in rows)}')
