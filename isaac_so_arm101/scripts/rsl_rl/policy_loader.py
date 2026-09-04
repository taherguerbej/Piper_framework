"""Load a frozen rsl_rl checkpoint as a bare ActorCritic (no env wrapper), for the two-policy
Phase 1b harness. `check_against_runner.py` asserts it equals `OnPolicyRunner.get_inference_policy`.
"""

from __future__ import annotations

import torch
from rsl_rl.modules import ActorCritic


def load_actor(ckpt_path: str, n_actor_obs: int, n_critic_extra: int, num_actions: int, cfg, device="cuda:0"):
    """cfg = the runner cfg dataclass (has .policy with the MLP dims); obs_groups policy=['policy'],
    critic=['policy','critic'] -- the asymmetric map every v5 runner cfg uses."""
    obs = {"policy": torch.zeros(1, n_actor_obs, device=device), "critic": torch.zeros(1, n_critic_extra, device=device)}
    pol = cfg.policy
    ac = ActorCritic(obs, {"policy": ["policy"], "critic": ["policy", "critic"]}, num_actions,
                     actor_hidden_dims=pol.actor_hidden_dims, critic_hidden_dims=pol.critic_hidden_dims,
                     activation=pol.activation, init_noise_std=pol.init_noise_std,
                     actor_obs_normalization=getattr(cfg, "empirical_normalization", False),
                     critic_obs_normalization=getattr(cfg, "empirical_normalization", False)).to(device)
    sd = torch.load(ckpt_path, map_location=device)["model_state_dict"]
    # rsl_rl's ActorCritic.load_state_dict returns a bool; the base Module returns the key report
    missing, unexpected = torch.nn.Module.load_state_dict(ac, sd, strict=False)
    missing = [m for m in missing if not m.startswith("critic")]; unexpected = [u for u in unexpected if not u.startswith("critic")]
    assert not missing and not unexpected, (missing, unexpected)
    ac.eval()
    return ac


@torch.no_grad()
def act(ac, obs_tensor):
    return ac.act_inference({"policy": obs_tensor})
