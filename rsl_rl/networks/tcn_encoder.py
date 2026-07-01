import math
from dataclasses import dataclass
import torch
import torch.nn as nn
from rsl_rl.utils import resolve_nn_activation

@dataclass
class Conv1dLayerCfg:
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int = 0

    def output_length(self, length_in: int) -> int:
        return math.floor((length_in + 2 * self.padding - self.kernel_size) / self.stride) + 1


class TCNEncoder(nn.Module):
    def __init__(
        self,
        num_history_frames: int,
        obs_dim_per_frame: int,
        latent_dim: int = 8,              # The output layer (ẑ) is 8 dimensional
        projection_hidden_dim: int = 256, # 1 hidden layer of size 256
        conv_layers: list[Conv1dLayerCfg] | None = None,
        activation: str = "elu",
    ) -> None:
        super().__init__()

        self.num_history_frames = num_history_frames
        self.obs_dim_per_frame = obs_dim_per_frame
        self.latent_dim = latent_dim

        if conv_layers is None:
            cfg_layers = [
                Conv1dLayerCfg(obs_dim_per_frame, 32, 8, 4),
                Conv1dLayerCfg(32, 32, 5, 1),
                Conv1dLayerCfg(32, 32, 5, 1),
            ]
        else:
            cfg_layers = conv_layers
            cfg_layers[0].in_channels = obs_dim_per_frame

        # Stack Conv1d
        conv_modules: list[nn.Module] = []
        L = num_history_frames 

        for i, cfg in enumerate(cfg_layers):
            L_out = cfg.output_length(L)
            if L_out <= 0:
                raise ValueError(
                    f"Conv1d layer [{i}] produces temporal length {L_out} <= 0."
                )
            conv_modules.append(
                nn.Conv1d(
                    cfg.in_channels,
                    cfg.out_channels,
                    kernel_size=cfg.kernel_size,
                    stride=cfg.stride,
                    padding=cfg.padding,
                )
            )
            conv_modules.append(resolve_nn_activation(activation))
            L = L_out

        self.conv_stack = nn.Sequential(*conv_modules)

        self._L_out = L
        self._out_channels = cfg_layers[-1].out_channels

        # Final projection (MLP): out_channels * L_out → 256 → 8
        flatten_dim = self._out_channels * self._L_out
        
        self.projection = nn.Sequential(
            nn.Linear(flatten_dim, projection_hidden_dim),
            resolve_nn_activation(activation),
            nn.Linear(projection_hidden_dim, latent_dim)
        )

        print(
            f"[TCNEncoder] frames={num_history_frames} | obs/frame={obs_dim_per_frame} | "
            f"conv: {[(c.in_channels, c.out_channels, c.kernel_size, c.stride) for c in cfg_layers]} | "
            f"flatten={flatten_dim} → hidden={projection_hidden_dim} → latent={latent_dim}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert shape to a list to ensure TorchScript compatibility
        shape = list(x.shape)
        leading = shape[:-1]
        
        # Manually construct the new shape list 
        new_shape = leading + [self.num_history_frames, self.obs_dim_per_frame]
        
        # [..., T*D] -> [..., T, D]
        x = x.view(new_shape)

        # Prepare for Conv1d: [B_flat, Channels, T]
        batch_flat = list(x.shape)[:-2]          
        T = self.num_history_frames
        C = self.obs_dim_per_frame       

        x = x.reshape(-1, T, C).permute(0, 2, 1)     # [B_flat, C, T]
        
        # 1. Pass directly through the convolutions
        x = self.conv_stack(x)                       # [B_flat, out_ch, L_out]
        x = x.flatten(start_dim=1)                   # [B_flat, out_ch * L_out]
        
        # 2. Pass through the final MLP (flatten -> projection_hidden_dim -> latent_dim)
        x = self.projection(x)                       # [B_flat, latent_dim]

        # Reconstruct the final output shape list for TorchScript
        final_shape = batch_flat + [self.latent_dim]
        
        return x.view(final_shape)