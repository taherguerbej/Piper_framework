"""CPU-only checkpoint probe on fixed, pre-terminal validation observations.

Descriptive network/exploration measurements, not a policy rollout or causal test.
Uses 1024 fixed rows and 256 raw Gaussian draws per row, including the mapper's dead zone.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.modules import ActorCritic

torch.set_num_threads(1)
ISAAC = Path('/mnt/data/isaac_so_arm101')
sys.path.insert(0, str(ISAAC / 'scripts/rsl_rl'))
import rl_ap_obs_spec_v1 as S
from phasea_common import load_cell, outcomes, load_contract_frozen

CELL = ISAAC / 'p3_results/phaseC/confirm_2026-09-13/policy_f3_val22345'
X = np.load(CELL / 'obs_v1.npz')['X']
ends = np.array([o.termination_step for o in outcomes(load_cell(CELL), load_contract_frozen())])
all_rows = []
for t in range(X.shape[0]):
    ids = np.flatnonzero(t < ends)
    if len(ids):
        all_rows.append(np.concatenate([X[max(t-3+i, 0), ids] for i in range(4)], axis=1))
all_rows = np.concatenate(all_rows)
rng = np.random.default_rng(20260914)
obs = all_rows[rng.choice(len(all_rows), min(1024, len(all_rows)), replace=False)]


def angular(a, b):
    return np.abs(np.degrees(np.arctan2(a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0], (a*b).sum(-1))))


def pct(a):
    return dict(zip(['p10','p50','p90'], [float(x) for x in np.percentile(a, [10,50,90])]))


report = {'population': str(CELL), 'pre_terminal_rows_available': len(all_rows), 'sampled_rows': len(obs),
          'caveat': 'Fixed observations from another policy, not on-policy training states. Sensitivity perturbations are network probes, not physically consistent counterfactual scenes.',
          'checkpoints': []}
for seed, root, last in [(0, 'grid_e0', 2000), (1, 'grid_e0', 2000), (2, 'grid_e0_vfwindow_20260914', 1600)]:
    train = ISAAC / f'p3_results/phaseD/{root}/wd1_wt0_seed{seed}/train'
    rc = json.loads((train/'runner_cfg.json').read_text())
    for iteration in [0, last]:
        ck = train/f'model_{iteration}.pt'
        sd = torch.load(ck, map_location='cpu', weights_only=False)['model_state_dict']
        dummy = TensorDict({'policy': torch.zeros(1,68), 'critic': torch.zeros(1,6)}, batch_size=[1])
        with contextlib.redirect_stdout(io.StringIO()):
            actor = ActorCritic(dummy, rc['obs_groups'], 2, **{k:v for k,v in rc['policy'].items() if k!='class_name'})
        actor.load_state_dict(sd); actor.eval()
        def mean(x):
            with torch.no_grad():
                return actor.act_inference(TensorDict({'policy': torch.tensor(x,dtype=torch.float32)}, batch_size=[len(x)])).numpy()
        mu = mean(obs)
        std = sd['std'].numpy() if 'std' in sd else np.exp(sd['log_std'].numpy())
        prev = obs[:,-S.OBS_DIM:][:,S.IDX['last_action']].copy()
        # Initial observations carry (0,0); the environment's initial direction is (1,0).
        prev[np.linalg.norm(prev,axis=1)<.5] = [1,0]
        def mapped(a, previous):
            n = np.linalg.norm(a,axis=-1,keepdims=True)
            return np.where(n>.05,a/np.maximum(n,1e-30),previous)
        central = mapped(mu,prev)
        sampled = mu[:,None,:]+rng.normal(size=(len(obs),256,2))*std
        directions = mapped(sampled,prev[:,None,:])
        delta = angular(central[:,None,:],directions)
        item = {'seed':seed,'checkpoint':str(ck),'sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),
                'raw_std':std.tolist(),'mean_norm':pct(np.linalg.norm(mu,axis=1)),
                'per_state_p90_angular_deviation_deg':pct(np.percentile(delta,90,axis=1)),
                'fraction_draws_over_15deg':float((delta>15).mean()),
                'fraction_draws_in_dead_zone':float((np.linalg.norm(sampled,axis=-1)<=.05).mean())}
        changes = {}
        for axis in ['x','y']:
            a=np.radians(1);c=np.cos(a);s=np.sin(a)
            R=np.array([[1,0,0],[0,c,-s],[0,s,c]]) if axis=='x' else np.array([[c,0,s],[0,1,0],[-s,0,c]])
            modified=obs.copy().reshape(-1,4,S.OBS_DIM)
            modified[:,:,S.IDX['bearing_cam']] = modified[:,:,S.IDX['bearing_cam']] @ R.T
            changes['bearing_rotation_1deg_'+axis]=pct(angular(central,mapped(mean(modified.reshape(-1,68)),prev)))
        modified=np.tile(obs[:,-17:],(1,4))
        changes['replace_history_with_current']=pct(angular(central,mapped(mean(modified),prev)))
        item['heading_sensitivity_deg']=changes
        report['checkpoints'].append(item)
        print(json.dumps(item),flush=True)
(Path(__file__).parent/'plateau_probe.json').write_text(json.dumps(report,indent=2)+'\n')
