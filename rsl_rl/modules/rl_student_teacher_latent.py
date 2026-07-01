from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.networks import MLP, EmpiricalNormalization, LatentActor
from rsl_rl.networks.tcn_encoder import Conv1dLayerCfg
from rsl_rl.modules.rl_student_teacher import StudentTeacherDPPO


class StudentTeacherLatentDPPO(StudentTeacherDPPO):
    """Student-Teacher policy with latent architecture for D-PPO."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        latent_dim: int = 64,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        # Teacher (always MLP lateral)
        lateral_teacher_hidden_dims: list[int] = [256, 128],
        # Student: selection of lateral network
        lateral_net_type: Literal["mlp", "tcn"] = "mlp",
        lateral_student_hidden_dims: list[int] = [256, 128],
        # TCN kwargs — only if lateral_net_type="tcn"
        num_history_frames: int | None = None,
        tcn_mlp_hidden_dim: int = 32,
        tcn_conv_layers: list[Conv1dLayerCfg] | None = None,
        critic_obs_normalization: bool = False,
        freeze_actor_base_steps: int = 0,
        freeze_lateral_net_steps: int = 0,
        freeze_critic_steps: int = 0,
        **kwargs: dict[str, Any],
    ) -> None:
    
        super().__init__(obs, obs_groups, num_actions, activation=activation, **kwargs)

        # Dimensiones de observaciones
        policy_keys = obs_groups["policy"]
        key_noised, key_hist = policy_keys[0], policy_keys[1]
        num_obs_noised = obs[key_noised].shape[-1]
        num_obs_history = obs[key_hist].shape[-1]

        critic_keys = obs_groups["critic"]
        key_priv = critic_keys[1]
        num_obs_priv = obs[key_priv].shape[-1]

        self.num_obs_noised = num_obs_noised
        self.num_obs_history = num_obs_history
        self.num_obs_priv = num_obs_priv
        self.latent_dim = latent_dim
        self.critic_keys = critic_keys

        self.freeze_actor_base_steps = freeze_actor_base_steps #TODO descongelado 0.0
        self.freeze_lateral_net_steps = freeze_lateral_net_steps # TODO self.freeze_actor_base_steps
        self.freeze_critic_steps = freeze_critic_steps
        self._current_step = 0

        # Teacher: LatentActor with lateral MLP (obs_priv → z)
        self.teacher = LatentActor(
            num_obs_noised=num_obs_noised,
            num_lateral_input=num_obs_priv,
            latent_dim=latent_dim,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=activation,
            lateral_net_type="mlp",
            lateral_hidden_dims=lateral_teacher_hidden_dims,
        )
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        # Student: LatentActor with configurable lateral network (MLP or TCN)
        if tcn_conv_layers is not None and len(tcn_conv_layers) > 0:
            if not isinstance(tcn_conv_layers[0], Conv1dLayerCfg):
                tcn_conv_layers = [
                    Conv1dLayerCfg(int(c[0]), int(c[1]), int(c[2]), int(c[3]))
                    for c in tcn_conv_layers
                ]
        else:
            tcn_conv_layers = None  # TCNEncoder will use its defaults

        student_tcn_kwargs: dict[str, Any] = {}
        if lateral_net_type == "tcn":
            student_tcn_kwargs = dict(
                num_history_frames=num_history_frames,
                tcn_mlp_hidden_dim=tcn_mlp_hidden_dim,
                tcn_conv_layers=tcn_conv_layers,   # None → defaults from paper
            )

        self.student = LatentActor(
            num_obs_noised=num_obs_noised,
            num_lateral_input=num_obs_history,
            latent_dim=latent_dim,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=activation,
            lateral_net_type=lateral_net_type,
            lateral_hidden_dims=lateral_student_hidden_dims,
            **student_tcn_kwargs,
        )
        self.student.set_actor_base_frozen(True) #TODO

        # Critic
        num_critic_obs = sum(obs[g].shape[-1] for g in critic_keys)
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        print(f"Critic MLP: {self.critic}")

        self.critic_obs_normalization = critic_obs_normalization
        self.critic_obs_normalizer = (
            EmpiricalNormalization(num_critic_obs) if critic_obs_normalization else nn.Identity()
        )
        self.set_critic_frozen(False) #TODO

        self.eval()

    def step_freeze_schedule(self) -> None:
        """Call once per learning iteration in the runner.

        Unfreezes ``actor_base`` of the student when
        ``freeze_actor_base_steps`` iterations are exceeded.
        """
        if self.freeze_actor_base_steps < 0 and self.freeze_lateral_net_steps < 0 and self.freeze_critic_steps < 0:
            return
        self._current_step += 1
        if self._current_step == self.freeze_actor_base_steps:
            self.student.set_actor_base_frozen(False)
            print(
                f"[StudentTeacherLatentDPPO] actor_base unfrozen "
                f"after {self._current_step} iterations."
            )
        if self._current_step == self.freeze_critic_steps:
            self.set_critic_frozen(False)
            print(
                f"[StudentTeacherLatentDPPO] critic unfrozen "
                f"after {self._current_step} iterations."
            )
        if self._current_step == self.freeze_lateral_net_steps:
            self.student.set_lateral_net_frozen(True)
            print(
                f"[StudentTeacherLatentDPPO] lateral_net frozen "
                f"after {self._current_step} iterations."
            )

    # Critic helpers
    def _get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.critic_keys], dim=-1)

    def evaluate_critic(self, obs: TensorDict) -> torch.Tensor:
        critic_obs = self.critic_obs_normalizer(self._get_critic_obs(obs))
        return self.critic(critic_obs)
    
    def set_critic_frozen(self, frozen: bool) -> None:
        """Freezes or unfreezes ``critic``."""
        for param in self.critic.parameters():
            param.requires_grad = not frozen
        print(f"[StudentTeacherLatentDPPO] critic {'frozen' if frozen else 'unfrozen'}.")

    # Auxiliary latent distillation loss
    def latent_distillation_loss(
        self,
        obs: TensorDict,
        loss_fn=torch.nn.functional.mse_loss,
    ) -> torch.Tensor:
        """||z - z_hat||² in latent space."""
        teacher_input = self.get_teacher_obs(obs)
        student_input = self.get_student_obs(obs)
        with torch.no_grad():
            z = self.teacher.get_latent(teacher_input)
        z_hat = self.student.get_latent(student_input)
        return loss_fn(z_hat, z)

    # Checkpoint loading
    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Loads parameters according to checkpoint origin.
 
        Case A — Checkpoint from ``ActorCriticLatent`` (Step 1, trained with PPO):
            Keys with ``"actor.actor_base"`` and ``"actor.lateral_net"``.
            Maps ``actor.*`` → ``teacher.*`` (inherits everything).
            Maps ``actor.actor_base.*`` → ``student.actor_base.*`` (base only).
 
        Case B — Checkpoint from Step 1 saved by this module:
            Keys with ``"teacher.actor_base"`` (saved as StudentTeacherLatentDPPO).
            Loads complete state dict and inherits ``actor_base`` teacher → student.
 
        Case C — Complete D-PPO checkpoint (Step 2 resumption):
            Keys with ``"student.*"`` and ``"critic.*"`` (no ``"teacher"`` in critic).
            Restores complete state dict as-is.
        """
        keys = list(state_dict.keys())
 
        # ---- Case A: checkpoint from ActorCriticLatent (from PPO Step 1) ----
        if any("actor.actor_base" in k for k in keys):
            # 1. Teacher inherits everything from actor (actor_base + lateral_net)
            teacher_sd = {
                k.replace("actor.", "", 1): v
                for k, v in state_dict.items()
                if k.startswith("actor.")
            }
            self.teacher.load_state_dict(teacher_sd, strict=True)
            
            # 2. Student inherits ONLY the actor_base
            student_actor_base_sd = {
                k.replace("actor.actor_base.", "", 1): v
                for k, v in state_dict.items()
                if k.startswith("actor.actor_base.")
            }
            self.student.actor_base.load_state_dict(student_actor_base_sd, strict=True)
 
            # obs_normalizer from actor → teacher_obs_normalizer if exists
            norm_sd = {
                k.replace("actor_obs_normalizer.", "", 1): v
                for k, v in state_dict.items()
                if k.startswith("actor_obs_normalizer.")
            }
            if norm_sd:
                self.teacher_obs_normalizer.load_state_dict(norm_sd, strict=False)
 
            # Freeze and set teacher to eval
            for param in self.teacher.parameters():
                param.requires_grad = False
            self.teacher.eval()
            self.loaded_teacher = True
            print(
                "[StudentTeacherLatentDPPO] Case A: ActorCriticLatent checkpoint loaded.\n"
                "  Teacher: actor_base and lateral_net loaded.\n"
                "  Student: actor_base inherited. lateral_net (history) starts random."
            )
            return False  # Does not resume Step 2
 
        # ---- Case B: checkpoint from Step 1 saved as this module ----------
        if any("teacher.actor_base" in k for k in keys):
            # Load everything that matches (teacher will auto-load its lateral_net and actor_base)
            nn.Module.load_state_dict(self, state_dict, strict=False)
 
            # Explicitly overwrite student's actor_base with teacher's
            self.student.actor_base.load_state_dict(self.teacher.actor_base.state_dict())
 
            # Freeze and set teacher to eval
            for param in self.teacher.parameters():
                param.requires_grad = False
            self.teacher.eval()
            self.loaded_teacher = True
            print(
                "[StudentTeacherLatentDPPO] Case B: Step 1 checkpoint (this module) loaded.\n"
                "  Teacher: restored completely.\n"
                "  Student: actor_base inherited from teacher."
            )
            return False  # Does not resume Step 2
 
        # ---- Case C: complete D-PPO checkpoint (Step 2 resumption) -----------
        if any("student." in k for k in keys) and any(
            "critic." in k and "teacher" not in k for k in keys
        ):
            nn.Module.load_state_dict(self, state_dict, strict=strict)
 
            # Ensure teacher is frozen and in eval
            for param in self.teacher.parameters():
                param.requires_grad = False
            self.teacher.eval()
            self.loaded_teacher = True
            print("[StudentTeacherLatentDPPO] Case C: complete D-PPO checkpoint loaded. Training resumed.")
            return True  # Resume Step 2
 
        raise ValueError(
            "[StudentTeacherLatentDPPO] Unrecognized state_dict. Expected cases:\n"
            "  A) keys 'actor.actor_base.*'   → ActorCriticLatent checkpoint (PPO Step 1)\n"
            "  B) keys 'teacher.actor_base.*' → checkpoint from this module (Step 1)\n"
            "  C) keys 'student.*' + 'critic.*' → D-PPO checkpoint (Step 2)"
        )