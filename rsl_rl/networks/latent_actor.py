# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from rsl_rl.networks import MLP
from .tcn_encoder import Conv1dLayerCfg, TCNEncoder

def _build_lateral_net(
    lateral_net_type: Literal["mlp", "tcn"],
    num_lateral_input: int,
    latent_dim: int,
    activation: str,
    # MLP kwargs
    lateral_hidden_dims: list[int] | None = None,
    # TCN kwargs
    num_history_frames: int | None = None,
    projection_hidden_dim: int = 32,
    tcn_conv_layers: list[Conv1dLayerCfg] | None = None,
) -> nn.Module:
    """Instantiates the lateral network according to ``lateral_net_type``."""
    if lateral_net_type == "mlp":
        return MLP(
            input_dim=num_lateral_input,
            output_dim=latent_dim,
            hidden_dims=lateral_hidden_dims or [256, 128],
            activation=activation,
        )

    if lateral_net_type == "tcn":
        if num_history_frames is None:
            raise ValueError(
                "`num_history_frames` is mandatory when `lateral_net_type='tcn'`."
            )
        if num_lateral_input % num_history_frames != 0:
            raise ValueError(
                f"`num_lateral_input` ({num_lateral_input}) must be divisible "
                f"by `num_history_frames` ({num_history_frames})."
            )
        
        obs_dim_per_frame = num_lateral_input // num_history_frames
        return TCNEncoder(
            num_history_frames=num_history_frames,
            obs_dim_per_frame=obs_dim_per_frame,
            latent_dim=latent_dim,
            projection_hidden_dim=projection_hidden_dim,
            conv_layers=tcn_conv_layers,   # None -> defaults from paper
            activation=activation,
        )

    raise ValueError(
        f"Unknown lateral_net_type: '{lateral_net_type}'. "
        "Allowed values: 'mlp', 'tcn'."
    )

# LatentActor

class LatentActor(nn.Module):
    """Actor with interchangeable latent network (MLP or TCNEncoder)."""

    def __init__(
        self,
        num_obs_noised: int,
        num_lateral_input: int,
        latent_dim: int,
        num_actions: int,
        # Actor base
        actor_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        # Selection of latent network
        lateral_net_type: Literal["mlp", "tcn"] = "mlp",
        # MLP latent
        lateral_hidden_dims: list[int] | None = None,
        # TCN latent
        num_history_frames: int | None = None,
        tcn_mlp_hidden_dim: int = 32,
        tcn_conv_layers: list[Conv1dLayerCfg] | None = None,
    ) -> None:
        super().__init__()

        self.num_obs_noised = num_obs_noised
        self.num_lateral_input = num_lateral_input
        self.latent_dim = latent_dim
        self.lateral_net_type = lateral_net_type

        # Encoder/Adaptation Module
        self.lateral_net: nn.Module = _build_lateral_net(
            lateral_net_type=lateral_net_type,
            num_lateral_input=num_lateral_input,
            latent_dim=latent_dim,
            activation=activation,
            lateral_hidden_dims=lateral_hidden_dims,
            num_history_frames=num_history_frames,
            projection_hidden_dim=tcn_mlp_hidden_dim,
            tcn_conv_layers=tcn_conv_layers,
        )

        # Actor base
        self.actor_base = MLP(
            input_dim=num_obs_noised + latent_dim,
            output_dim=num_actions,
            hidden_dims=actor_hidden_dims,
            activation=activation,
        )

        print(
            f"[LatentActor] obs_noised={num_obs_noised} | "
            f"lateral_input={num_lateral_input} | latent_dim={latent_dim} | "
            f"actions={num_actions} | lateral_net_type={lateral_net_type}"
        )
        print(f"  lateral_net: {self.lateral_net}")
        print(f"  actor_base:  {self.actor_base}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        obs_noised = x[..., : self.num_obs_noised]
        lateral = x[..., self.num_obs_noised : self.num_obs_noised + self.num_lateral_input]
        z = self.lateral_net(lateral)
        return self.actor_base(torch.cat([obs_noised, z], dim=-1))

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Returns only the latent vector z / z_hat."""
        lateral = x[..., self.num_obs_noised : self.num_obs_noised + self.num_lateral_input]
        return self.lateral_net(lateral)

    def set_actor_base_frozen(self, frozen: bool) -> None:
        """Freezes or unfreezes ``actor_base``."""
        for param in self.actor_base.parameters():
            param.requires_grad = not frozen
        print(f"[LatentActor] actor_base {'frozen' if frozen else 'unfrozen'}.")
    
    def set_lateral_net_frozen(self, frozen: bool) -> None:
        """Freezes or unfreezes ``lateral_net``."""
        for param in self.lateral_net.parameters():
            param.requires_grad = not frozen
        print(f"[LatentActor] lateral_net {'frozen' if frozen else 'unfrozen'}.")

    def __getitem__(self, idx: int):
        """Compatibility with ONNX exporter (expects nn.Sequential)."""
        if idx == 0:
            class _DummyLayer:
                def __init__(self, in_features: int) -> None:
                    self.in_features = in_features
            return _DummyLayer(self.num_obs_noised + self.num_lateral_input)
        raise IndexError(f"LatentActor only supports index 0, received {idx}.")