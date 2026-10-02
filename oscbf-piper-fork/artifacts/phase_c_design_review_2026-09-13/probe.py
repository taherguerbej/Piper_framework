"""CPU-only probes of current Phase-C source; no Isaac, edits or training.

Extract the actual action preprocessing and installed PPO transition method using
AST, avoiding Isaac imports. Outputs document behavior, not an acceptance verdict.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path('/mnt/data/isaac_so_arm101')
ENV = ROOT / 'scripts/rsl_rl/ap_rl_env.py'
PPO = ROOT / '.venv/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py'


def method(path, cls, name):
    tree = ast.parse(path.read_text())
    obj = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in obj.body if isinstance(n, ast.FunctionDef) and n.name == name)


step = method(ENV, 'APRecoverVecEnv', 'step')
body = next(n for n in step.body if isinstance(n, ast.With)).body
prefix = []
for node in body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'q_meas' for t in node.targets):
        break
    prefix.append(node)
probe = ast.FunctionDef(name='action_prefix', args=step.args,
    body=prefix + [ast.Return(value=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='dirs', ctx=ast.Load()))],
    decorator_list=[])
ns = {'torch': torch, 'dev': torch.device('cpu'), 'ACTION_DEAD': .05}
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[])), str(ENV), 'exec'), ns)
raw = torch.tensor([[2., 1.], [0., 0.]], dtype=torch.float64)
actual = ns['action_prefix'](SimpleNamespace(dirs=torch.tensor([[1.,0.],[1.,0.]])), raw)
clipped = raw[0].clamp(-1, 1); clipped /= clipped.norm()
assert torch.allclose(actual[0], torch.tensor([2.,1.], dtype=torch.float64) / 5**.5)
assert not torch.allclose(actual[0], clipped)
assert torch.equal(actual[1], torch.tensor([1.,0.], dtype=torch.float64))

proc = method(PPO, 'PPO', 'process_env_step')
ns2 = {'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[proc], type_ignores=[])), str(PPO), 'exec'), ns2)
saved = []
policy = SimpleNamespace(update_normalization=lambda obs: None, reset=lambda dones: None)
transition = SimpleNamespace(values=torch.tensor([[10.]]), clear=lambda: None)
alg = SimpleNamespace(policy=policy, rnd=None, transition=transition, gamma=.99, device='cpu',
                      storage=SimpleNamespace(add_transitions=lambda t: saved.append(t.rewards.clone())))
ns2['process_env_step'](alg, None, torch.tensor([0.]), torch.tensor([1]), {'time_outs': torch.tensor([True])})
ns2['process_env_step'](alg, None, torch.tensor([0.]), torch.tensor([1]), {'time_outs': torch.tensor([False])})
assert abs(saved[0].item()-9.9) < 1e-5 and saved[1].item() == 0
result = dict(action_raw=raw.tolist(), current_direction=actual.tolist(),
              registered_clip_then_normalize_direction=clipped.tolist(),
              angle_difference_degrees=45-float(torch.rad2deg(torch.atan2(actual[0,1],actual[0,0]))),
              timeout_raw_reward=0, pretransition_value=10, gamma=.99,
              timeout_stored_reward=saved[0].item(), finite_terminal_stored_reward=saved[1].item(),
              source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ENV,PPO)},
              scope='Actual source fragments with CPU doubles; no live environment/renderer coverage')
print(json.dumps(result, indent=2))
