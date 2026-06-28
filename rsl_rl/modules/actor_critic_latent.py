# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.networks import EmpiricalNormalization
from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.networks.latent_actor import LatentActor


class ActorCriticLatent(ActorCritic):
    """Latent ActorCritic."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        latent_dim: int = 64,
        lateral_hidden_dims: list[int] = [256, 128],
        actor_hidden_dims: list[int] = [256, 256, 256],
        **kwargs: dict[str, Any],
    ) -> None:
        
        super().__init__(
            obs,
            obs_groups,
            num_actions,
            actor_hidden_dims=actor_hidden_dims,
            **kwargs,
        )

        policy_keys = obs_groups["policy"]

        key_noised = policy_keys[0]
        key_priv = policy_keys[1]

        num_obs_noised = obs[key_noised].shape[-1]
        num_obs_priv = obs[key_priv].shape[-1]

        self.num_obs_noised = num_obs_noised
        self.num_obs_priv = num_obs_priv

        # Replace flat MLP actor with LatentActor
        self.actor = LatentActor(
            num_obs_noised=num_obs_noised,
            num_lateral_input=num_obs_priv,
            latent_dim=latent_dim,
            num_actions=num_actions,
            lateral_hidden_dims=lateral_hidden_dims,
            actor_hidden_dims=actor_hidden_dims,
            activation=kwargs.get("activation", "elu"),
        )
        print(f"[ActorCriticLatent] Actor replaced with LatentActor: {self.actor}")

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Loads parameters; returns True if training is resumed."""
        super_result = super().load_state_dict(state_dict, strict=strict)
        return super_result