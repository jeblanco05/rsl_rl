# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.modules import StudentTeacher, StudentTeacherRecurrent
from rsl_rl.storage import RolloutStorage


class DPPO:
    """Distillation-PPO algorithm (D-PPO).

    Combines a distillation (behavior cloning) loss from a frozen teacher with a PPO loss,
    allowing the student to both imitate the teacher and continue exploring via RL.

    The total loss is:
        L_total = alpha * L_distillation + beta * L_PPO

    Reference:
        Zhang et al., "Distillation-PPO: A Novel Two-Stage Reinforcement Learning Framework
        for Humanoid Robot Perceptive Locomotion", IROS 2025.
    """

    policy: StudentTeacher | StudentTeacherRecurrent
    """The student-teacher policy module."""

    def __init__(
        self,
        policy: StudentTeacher | StudentTeacherRecurrent,
        # PPO parameters
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        # Distillation parameters
        distillation_loss_coef: float = 0.5,
        ppo_loss_coef: float = 0.5,
        latent_distillation_coef: float = 0.0,
        distillation_loss_type: str = "mse",
        # General
        device: str = "cpu",
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # Policy
        self.policy = policy
        self.policy.to(self.device)

        # Storage (initialized later)
        self.storage: RolloutStorage | None = None
        self.transition = RolloutStorage.Transition()

        # Optimizer — covers both student actor and critic
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # PPO hyperparameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        # D-PPO loss coefficients (alpha and beta in the paper)
        self.distillation_loss_coef = distillation_loss_coef
        self.ppo_loss_coef = ppo_loss_coef
        self.latent_distillation_coef = latent_distillation_coef

        # Distillation loss function
        loss_fn_dict = {
            "mse": nn.functional.mse_loss,
            "huber": nn.functional.huber_loss,
        }
        if distillation_loss_type not in loss_fn_dict:
            raise ValueError(
                f"Unknown distillation loss type: {distillation_loss_type}. "
                f"Supported: {list(loss_fn_dict.keys())}"
            )
        self.distillation_loss_fn = loss_fn_dict[distillation_loss_type]

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
    ) -> None:
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample student actions and collect all quantities needed for PPO + distillation."""
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # Student stochastic action (used for env stepping and PPO log-prob)
        self.transition.actions = self.policy.act(obs).detach()

        # Student value estimate (PPO critic)
        self.transition.values = self.policy.evaluate_critic(obs).detach()

        # Log-prob of the sampled action under the current student distribution
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()

        # Teacher action used as distillation target (stored as privileged_actions)
        self.transition.privileged_actions = self.policy.evaluate(obs).detach()

        # Record observations
        self.transition.observations = obs
        torch.cuda.synchronize()

        return self.transition.actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        # Update student normalizers
        self.policy.update_normalization(obs)

        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        last_values = self.policy.evaluate_critic(obs).detach()
        self.storage.compute_returns(
            last_values,
            self.gamma,
            self.lam,
            normalize_advantage=not self.normalize_advantage_per_mini_batch,
        )

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_distillation_loss = 0.0
        mean_latent_loss = 0.0
        
        is_actor_frozen = False
        is_lateral_net_frozen = False
        is_critic_frozen = False

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hidden_states_batch,
            masks_batch,
        ) in generator:
            original_batch_size = obs_batch.batch_size[0]

            if hasattr(self.policy.student, "actor_base"):
                is_actor_frozen = not any(param.requires_grad for param in self.policy.student.actor_base.parameters())
                is_lateral_net_frozen = not any(param.requires_grad for param in self.policy.student.lateral_net.parameters())
                is_critic_frozen = not any(param.requires_grad for param in self.policy.critic.parameters())


            # ---- per-mini-batch advantage normalisation ----
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )
            # ---- re-evaluate student under current parameters ----
            self.policy.act(obs_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate_critic(obs_batch)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]
            # ---- adaptive learning rate (KL-based) ----
            if self.desired_kl is not None and self.schedule == "adaptive" and not is_actor_frozen:
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        dim=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # ---- PPO surrogate loss ----
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # ---- PPO value loss ----
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.max(
                    (value_batch - returns_batch).pow(2),
                    (value_clipped - returns_batch).pow(2),
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            
            # TODO
            if is_actor_frozen:
                entropy_coef = 0.0 
                surrogate_loss_coef = 0.0
                self.distillation_loss_coef = 1.0
                self.ppo_loss_coef = 0.3
                if is_critic_frozen:
                    self.ppo_loss_coef = 0.0

            else:
                entropy_coef = self.entropy_coef 
                surrogate_loss_coef = 1.0
                self.distillation_loss_coef = 0.5
                self.ppo_loss_coef = 0.5
            
            if is_lateral_net_frozen:
                self.distillation_loss_coef = 0.0
                self.ppo_loss_coef = 1.0
                self.latent_distillation_coef = 0.0
            # surrogate_loss_coef = 1.0
            # entropy_coef = self.entropy_coef

            ppo_loss = (
                surrogate_loss_coef * surrogate_loss
                + self.value_loss_coef * value_loss
                - entropy_coef * entropy_batch.mean()
            )

            # ---- Distillation loss (teacher actions vs student mean actions) ----
            # Re-compute teacher actions from stored obs (no grad through teacher)
            student_mean_actions = self.policy.act_inference(obs_batch)
            with torch.no_grad():
                teacher_actions = self.policy.evaluate(obs_batch)
            distillation_loss = self.distillation_loss_fn(student_mean_actions, teacher_actions)

            # ---- Latent distillation loss z -> z_hat (opcional) ----
            if self.latent_distillation_coef > 0.0 and hasattr(self.policy, "latent_distillation_loss"):
                latent_loss = self.policy.latent_distillation_loss(obs_batch, self.distillation_loss_fn)
            else:
                latent_loss = torch.tensor(0.0, device=self.device)

            # ---- Combined loss ----
            total_loss = (self.distillation_loss_coef * distillation_loss
                + self.ppo_loss_coef * ppo_loss
                + self.latent_distillation_coef * latent_loss
            )

            # ---- Gradient step ----
            self.optimizer.zero_grad()
            total_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # ---- Accumulate losses for logging ----
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_distillation_loss += distillation_loss.item()
            mean_latent_loss += latent_loss.item()


        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_distillation_loss /= num_updates
        mean_latent_loss /= num_updates

        self.storage.clear()

        return {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "behavior": mean_distillation_loss,
            "latent": mean_latent_loss,
        }

    def broadcast_parameters(self) -> None:
        model_params = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self) -> None:
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel