"""For every over-cap pose in the seed-12345 benchmark cells: where in the episode it sits, what the stored vf was,
and what the FIXED evaluator returns for the bare target (no leaves). With no leaves the fixed value is an UPPER bound
on the fixed value with leaves, and the pre-fix bug only ever under-counted; so fixed_noleaf == 0 proves the stored
value (0) is exactly what the fixed evaluator would have produced. CPU, read-only."""
import sys, glob, json, numpy as np, torch
sys.path.insert(0, '/mnt/data/isaac_so_arm101/scripts/rsl_rl')
import ap1_common as C
from phasea_common import load_contract_frozen, load_cell, outcomes
SS = 4
CAMSS = (C.CAM1[0]*SS, C.CAM1[1]*SS, C.CAM1[2]*SS, C.CAM1[3]*SS, C.W_IMG*SS, C.H_IMG*SS, C.PAD*SS)
fx, fy, cx, cy, Wc, Hc, pad = CAMSS; CAP = 2*pad + max(Wc, Hc)
cube = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=torch.float64)
def prefix_side(c):
    z = c[:, 2]; k = c[:, None, :] + C.R_T*cube[None]; cz = k[..., 2].clamp(min=1e-6)
    cu = k[..., 0]/cz*fx + cx; cv = k[..., 1]/cz*fy + cy; ok = z > C.R_T
    su = torch.ceil(cu.max(1).values) - torch.floor(cu.min(1).values) + 3
    sv = torch.ceil(cv.max(1).values) - torch.floor(cv.min(1).values) + 3
    return torch.where(ok, torch.maximum(su, sv), torch.ones_like(su)), ok
contract = load_contract_frozen()
rows = []
for cell in sorted(glob.glob(sys.argv[1])):
    d = load_cell(cell); z = d['ap2']
    term = np.array([o.termination_step for o in outcomes(d, contract)])
    pc = torch.from_numpy(z['p_cam'].astype(np.float64)); T, N, _ = pc.shape
    side, ok = prefix_side(pc.reshape(-1, 3)); over = ((side > CAP) & ok).reshape(T, N)
    ts, ns = np.nonzero(over.numpy())
    c_cam = pc[ts, ns]
    # bare target: one disc far behind the camera, negligible radius
    K = 1; dc = torch.full((len(ts), K, 3), -100.0, dtype=torch.float64); dn = torch.zeros((len(ts), K, 3), dtype=torch.float64); dn[..., 2] = 1
    dr = torch.full((len(ts), K), 1e-6, dtype=torch.float64)
    vf_fixed_bare = C.vf_perenv(c_cam, dc, dn, dr, CAMSS, dtype=torch.float32)[0].numpy() if len(ts) else np.zeros(0)
    for t, n, vb in zip(ts, ns, vf_fixed_bare):
        rows.append(dict(cell=cell.split('/')[-1], step=int(t), env=int(n), driving=bool(z['amp'][t, n] > 0), before_terminal=bool(t < term[n]),
                         stored_vf=float(z['vf'][t, n]), fixed_vf_bare_target=float(vb), z_cm=float(c_cam[list(ts).index(t) if False else 0, 2]*0) or float(pc[t, n, 2]*100),
                         range_cm=float(pc[t, n].norm()*100)))
    for v in d.values():
        if hasattr(v, 'close'): v.close()
print(f"{'cell':18s} {'step':>4s} {'env':>3s} driving pre-term  stored_vf  fixed_bare  z_cm  range_cm")
for r in rows:
    print(f"{r['cell']:18s} {r['step']:4d} {r['env']:3d} {str(r['driving']):7s} {str(r['before_terminal']):8s} {r['stored_vf']:9.4f} {r['fixed_vf_bare_target']:10.4f} {r['z_cm']:6.2f} {r['range_cm']:8.2f}")
json.dump(rows, open(sys.argv[2], 'w'), indent=1)
print('n over-cap', len(rows), '| pre-terminal', sum(r['before_terminal'] for r in rows), '| driving', sum(r['driving'] for r in rows),
      '| fixed bare-target vf > 0:', sum(r['fixed_vf_bare_target'] > 0 for r in rows), '| stored vf > 0:', sum(r['stored_vf'] > 0 for r in rows))
