"""CPU regressions for the three ranked findings of PHASE_C_ENV_DESIGN_AUDIT_2026-09-13 (oscbf-piper-fork), as resolved by the
PHASE_B §8 amendments of 2026-09-13:

  1. the shared action mapping `ap_rl_action.direction_from_action` (normalise-raw, dead zone, finite-checked) -- and that BOTH
     the training env and the harness's --driver policy call it (source scan), so one definition exists;
  2. PPO stores the finite-budget terminal as written: through the INSTALLED rsl_rl `PPO.process_env_step`, a done row with
     time_outs=False keeps its raw reward, and with time_outs=True it would have gained gamma*V (the mechanism the env no longer
     triggers: `ap_rl_env.step` returns time_outs all-False, asserted by source scan);
  3. the actor initialisation belongs to training_seed: under train_ap.py's protocol (env seeds torch with the scene seed and
     consumes the streams, then seed_policy_init(training_seed) right before the runner) the initial weights are identical
     across scene seeds and reset workloads, and differ across training seeds.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_ap_rl_action.py
"""
from __future__ import annotations

import ast, math, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ap_rl_action import ACTION_DEAD, direction_from_action, seed_policy_init  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------ 1. the mapping
print("1. direction_from_action")
prev = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
# float64 on purpose: float32(0.05) = 0.0500000007 > 0.05, so the boundary row is only "exactly dead" in float64
a = torch.tensor([[2.0, 1.0], [0.0, 0.0], [0.03, 0.03], [-0.5, 0.0], [ACTION_DEAD, 0.0], [ACTION_DEAD + 1e-6, 0.0]], dtype=torch.float64)
d = direction_from_action(a, prev)
check("output is float64 (B, 2)", d.dtype == torch.float64 and tuple(d.shape) == (6, 2))
check("saturated [2, 1] -> heading atan2(raw) = 26.565 deg (NOT the clipped 45 deg)",
      abs(math.degrees(math.atan2(float(d[0, 1]), float(d[0, 0]))) - 26.56505117707799) < 1e-9, f"{math.degrees(math.atan2(float(d[0, 1]), float(d[0, 0]))):.6f} deg")
check("mapped rows are unit", bool((d[[0, 3, 5]].norm(dim=-1) - 1).abs().max() < 1e-12))
check("zero keeps previous", torch.equal(d[1], prev[1]))
check("||a|| = 0.042 < dead keeps previous", torch.equal(d[2], prev[2]))
check("||a|| == dead exactly keeps previous (strict >)", torch.equal(d[4], prev[4]))
check("||a|| = dead + 1e-6 maps (prev was [0, 1], output [1, 0])", torch.equal(d[5], torch.tensor([1.0, 0.0], dtype=torch.float64)))
check("float32 input is accepted and mapped", direction_from_action(torch.tensor([[0.0, 3.0]], dtype=torch.float32), prev[:1]).tolist() == [[0.0, 1.0]])
check("[-0.5, 0] -> [-1, 0]", torch.allclose(d[3], torch.tensor([-1.0, 0.0], dtype=torch.float64)))
for bad, nm in ((float("nan"), "NaN"), (float("inf"), "inf"), (-float("inf"), "-inf")):
    try:
        direction_from_action(torch.tensor([[bad, 0.0], [1.0, 0.0]]), prev[:2]); check(f"{nm} raises", False)
    except ValueError as e:
        check(f"{nm} raises ValueError naming the env", "envs [0]" in str(e), str(e)[:60])
try:
    direction_from_action(torch.zeros(3, 3), prev[:3]); check("wrong shape raises", False)
except ValueError:
    check("wrong shape raises", True)
# large-magnitude stability: the heading of [1e6, 1e6] is 45 deg, of [1e-3, 0] (above dead? no: 1e-3 < 0.05) keeps prev
d2 = direction_from_action(torch.tensor([[1e6, 1e6], [1e-3, 0.0]], dtype=torch.float32), prev[:2])
check("[1e6, 1e6] -> 45 deg unit", abs(float(d2[0, 0]) - math.sqrt(0.5)) < 1e-9 and abs(float(d2[0, 1]) - math.sqrt(0.5)) < 1e-9)
check("[1e-3, 0] (below dead) keeps previous", torch.equal(d2[1], prev[1]))

# both consumers call the shared function; neither keeps a private normalisation
src_env = (HERE / "ap_rl_env.py").read_text(); src_h = (HERE / "ap1_osc.py").read_text(); src_pc = (HERE / "phasec_policy_path_check.py").read_text()
check("ap_rl_env.step calls direction_from_action", "self.dirs = direction_from_action(actions, self.dirs)" in src_env)
check("ap_rl_env has no private normalisation left", "a2 / nrm.clamp" not in src_env and "ACTION_DEAD = " not in src_env)
check("ap1_osc --driver policy calls the shared mapper", "from ap_rl_action import direction_from_action" in src_h and "self._dir_from_action(a2" in src_h)
check("ap1_osc has no private atan2-with-dead-zone left", "torch.where(nrm > 0.05, torch.atan2" not in src_h)
check("phasec_policy_path_check uses the shared mapper", "direction_from_action(" in src_pc and "np.where(nrm > 0.05" not in src_pc)

# ------------------------------------------------------------------ 2. PPO terminal handling through the installed rsl_rl
print("2. PPO stored reward at a finite-budget terminal (installed rsl_rl)")
from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.modules import ActorCritic  # noqa: E402
from tensordict import TensorDict  # noqa: E402

torch.manual_seed(0)
N = 4
obs = TensorDict({"policy": torch.randn(N, 8), "critic": torch.randn(N, 2)}, batch_size=[N])
pol = ActorCritic(obs, {"policy": ["policy"], "critic": ["policy", "critic"]}, 2, actor_hidden_dims=[16], critic_hidden_dims=[16], init_noise_std=1.0)
ppo = PPO(pol, gamma=0.99, device="cpu")
ppo.init_storage("rl", N, 2, obs, (2,))
ppo.act(obs); V = ppo.transition.values.clone().squeeze(-1)
ppo.process_env_step(obs, torch.zeros(N), torch.ones(N), {"time_outs": torch.zeros(N, dtype=torch.bool)})
r_term = ppo.storage.rewards[0].squeeze(-1).clone()
ppo.act(obs)
ppo.process_env_step(obs, torch.zeros(N), torch.ones(N), {"time_outs": torch.ones(N, dtype=torch.bool)})
r_boot = ppo.storage.rewards[1].squeeze(-1).clone()
check("time_outs=False: stored reward == raw reward (0)", bool((r_term == 0).all()), f"{r_term.tolist()}")
check("time_outs=True would store gamma*V (the mechanism the env no longer triggers)", bool(torch.allclose(r_boot, 0.99 * V, atol=1e-6)), f"V {V.tolist()[:2]} -> {r_boot.tolist()[:2]}")
# the env's contract, by source: the returned time_outs is all-False
tree = ast.parse(src_env)
step_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step")
assigns = [n for n in ast.walk(step_fn) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "time_outs" for t in n.targets)]
src_assign = ast.get_source_segment(src_env, assigns[0]) if assigns else ""
check("ap_rl_env.step assigns time_outs = torch.zeros(..., bool) (C is a true terminal)", len(assigns) == 1 and "torch.zeros(N, dtype=torch.bool" in src_assign, src_assign[:70])
check("ap_rl_env.step no longer derives time_outs from bucket C", 'bucket == "TIMEOUT"' not in src_env)

# ------------------------------------------------------------------ 3. seed ownership under train_ap.py's protocol
print("3. training_seed owns the actor initialisation")


def build(training_seed, scene_seed, workload):
    torch.manual_seed(training_seed); np.random.seed(training_seed)     # train_ap.py:43 (before the env)
    torch.manual_seed(scene_seed)                                         # ap_rl_env.py: the env re-seeds torch with the scene seed
    for _ in range(workload):                                             # resets consume the global streams
        torch.rand(37); np.random.rand(11)
    seed_policy_init(training_seed)                                       # train_ap.py: right before the runner
    net = ActorCritic(obs, {"policy": ["policy"], "critic": ["policy", "critic"]}, 2, actor_hidden_dims=[16], critic_hidden_dims=[16])
    return torch.cat([p.detach().flatten() for p in net.parameters()])


w0 = build(0, 30000, 0); w0b = build(0, 30007, 5); w0c = build(0, 12345, 50); w1 = build(1, 30007, 5); w2 = build(2, 30014, 0)
check("same training seed, different scene seed / workload -> identical weights", torch.equal(w0, w0b) and torch.equal(w0, w0c))
check("different training seeds -> different weights", not torch.equal(w0, w1) and not torch.equal(w1, w2) and not torch.equal(w0, w2))
src_t = (HERE / "train_ap.py").read_text()
i_env, i_seed, i_runner = src_t.index("env = APRecoverVecEnv("), src_t.index("seed_policy_init(args.training_seed)"), src_t.index("runner = OnPolicyRunner(")
check("train_ap.py calls seed_policy_init AFTER the env and BEFORE the runner", i_env < i_seed < i_runner)
check("train_ap.py refuses a non-empty outdir", "REFUSED" in src_t and "--overwrite" in src_t)

# ------------------------------------------------------------------ 4. the other diagnostic fixes, by source
print("4. diagnostics")
src_osc = (HERE / "ap_osc.py").read_text()
check("ap_osc.OSC has a trace flag guarding the wall lists", "trace=True" in src_osc and "if self.trace:" in src_osc)
check("ap_rl_env builds the OSC with trace=False", "trace=False" in src_env)
check("ap_rl_env aborts on an exhausted reset-retry budget", "reset retry budget" in src_env and "raise RuntimeError" in src_env and "reset_flagged" not in src_env)
check("ap_rl_env asserts finite observation rows on the training path", "non-finite observation row" in src_env)

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
