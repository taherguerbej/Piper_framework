"""Custom rsl_rl ActorCritic for RGBD + proprioception.

Why this exists:
  rsl_rl 3.0.1's stock ActorCritic asserts every obs group is 1D (actor_critic.py:43),
  so an (N, H, W, C) image group can't go through it directly. This subclass keeps
  the rsl_rl PPO/runner machinery intact but routes the 'image' obs group through
  a small CNN encoder and the 'policy' (proprio) group through an optional
  EmpiricalNormalization, then concatenates [proprio, visual_features] for the
  actor/critic MLPs.

Wiring: set policy.class_name = "RGBDActorCritic" in the PPO runner cfg. The class
is injected into rsl_rl.runners.on_policy_runner globals at import time so the
runner's `eval(class_name)` resolves it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.networks import MLP, EmpiricalNormalization


class RGBDActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims=(256, 128),
        critic_hidden_dims=(256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        image_group: str = "image",
        proprio_group: str = "policy",
        visual_feat_dim: int = 64,
        **kwargs,
    ):
        if kwargs:
            print(
                "RGBDActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        self.obs_groups = obs_groups
        self.image_group = image_group
        self.proprio_group = proprio_group

        # --- infer shapes from a sample obs dict ---
        img = obs[image_group]
        if img.ndim == 4:
            _, self.img_h, self.img_w, self.img_c = img.shape
        elif img.ndim == 2:
            raise ValueError(
                f"RGBDActorCritic expected 4D image obs (N,H,W,C); got flat {tuple(img.shape)}. "
                "Either keep the obs term shape (H,W,C) or extend this class with an explicit reshape."
            )
        else:
            raise ValueError(f"Unsupported image obs shape: {tuple(img.shape)}")

        proprio = obs[proprio_group]
        assert proprio.ndim == 2, f"proprio group must be (N, D); got {tuple(proprio.shape)}"
        proprio_dim = proprio.shape[-1]

        # --- CNN encoder ---
        conv = nn.Sequential(
            nn.Conv2d(self.img_c, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = conv(torch.zeros(1, self.img_c, self.img_h, self.img_w)).shape[-1]
        self.encoder = nn.Sequential(
            conv,
            nn.Linear(flat_dim, visual_feat_dim),
            nn.ReLU(),
        )
        self.visual_feat_dim = visual_feat_dim

        # --- actor / critic MLPs over [proprio, visual_feat] ---
        total_dim = proprio_dim + visual_feat_dim
        self.actor = MLP(total_dim, num_actions, list(actor_hidden_dims), activation)
        self.critic = MLP(total_dim, 1, list(critic_hidden_dims), activation)

        # --- proprio-only normalization ---
        self.actor_obs_normalization = actor_obs_normalization
        self.critic_obs_normalization = critic_obs_normalization
        self.actor_obs_normalizer = (
            EmpiricalNormalization(proprio_dim) if actor_obs_normalization else nn.Identity()
        )
        self.critic_obs_normalizer = (
            EmpiricalNormalization(proprio_dim) if critic_obs_normalization else nn.Identity()
        )

        # --- action distribution ---
        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {noise_std_type}")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

        print(f"[RGBDActorCritic] image group '{image_group}': "
              f"(H={self.img_h}, W={self.img_w}, C={self.img_c}) → visual feat {visual_feat_dim}")
        print(f"[RGBDActorCritic] proprio group '{proprio_group}': dim={proprio_dim}")
        print(f"[RGBDActorCritic] CNN encoder:\n{self.encoder}")
        print(f"[RGBDActorCritic] Actor MLP: {self.actor}")
        print(f"[RGBDActorCritic] Critic MLP: {self.critic}")

    # ----- helpers -----

    def _encode_image(self, img_obs: torch.Tensor) -> torch.Tensor:
        # (N, H, W, C) → (N, C, H, W) for Conv2d
        x = img_obs.permute(0, 3, 1, 2).contiguous().float()
        return self.encoder(x)

    def _features(self, obs, normalizer) -> torch.Tensor:
        prop = normalizer(obs[self.proprio_group])
        vis = self._encode_image(obs[self.image_group])
        return torch.cat([prop, vis], dim=-1)

    # ----- rsl_rl ActorCritic interface -----

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, x):
        mean = self.actor(x)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:  # log
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs, **kwargs):
        x = self._features(obs, self.actor_obs_normalizer)
        self.update_distribution(x)
        return self.distribution.sample()

    def act_inference(self, obs):
        x = self._features(obs, self.actor_obs_normalizer)
        return self.actor(x)

    def evaluate(self, obs, **kwargs):
        x = self._features(obs, self.critic_obs_normalizer)
        return self.critic(x)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs):
        if self.actor_obs_normalization:
            self.actor_obs_normalizer.update(obs[self.proprio_group])
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(obs[self.proprio_group])

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True


# Register the class in the rsl_rl runner's module namespace so its
# `eval(class_name)` can find it. Importing this module is enough.
import rsl_rl.runners.on_policy_runner as _runner_mod  # noqa: E402

_runner_mod.RGBDActorCritic = RGBDActorCritic
