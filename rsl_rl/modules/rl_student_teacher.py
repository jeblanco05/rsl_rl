# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.networks import MLP, EmpiricalNormalization
from rsl_rl.modules.student_teacher import StudentTeacher


class StudentTeacherDPPO(StudentTeacher):
    """Student-Teacher policy extended with a critic head for D-PPO training.

    D-PPO requires the student to maintain its own value function in order to
    compute GAE returns and the PPO value loss.  This class adds a critic MLP
    (and optional observation normalizer) on top of :class:`StudentTeacher`
    without altering any of the existing student/teacher logic.

    The critic receives the same observations as the student (``policy`` obs
    group), mirroring the design of :class:`ActorCritic`.

    New constructor parameters
    --------------------------
    critic_hidden_dims : list[int]
        Hidden layer sizes for the critic MLP.  Defaults to ``[256, 256, 256]``.
    critic_obs_normalization : bool
        Whether to apply empirical normalisation to the critic observations.
        Defaults to ``False``.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        critic_hidden_dims: tuple[int] | list[int] = [256, 256, 256],
        critic_obs_normalization: bool = False,
        **kwargs: dict[str, Any],
    ) -> None:
        # Initialise everything from the parent class (student + teacher networks,
        # action noise, normalizers, distribution, etc.)
        super().__init__(obs, obs_groups, num_actions, **kwargs)

        # Compute the number of student/critic observations (same obs group)
        num_critic_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])

        # Critic MLP: obs -> scalar value estimate
        self.critic = MLP(num_critic_obs, 1, list(critic_hidden_dims), kwargs.get("activation", "elu"))
        print(f"Critic MLP (D-PPO): {self.critic}")

        # Optional critic observation normalizer
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()
        
        # =========================================================
        # PRUEBA 2: BLINDAJE DE MODOS Y GRADIENTES
        # =========================================================
        
        # 1. Congelar el Teacher explícitamente a nivel de autograd
        for param in self.teacher.parameters():
            param.requires_grad = False
            
        # 2. Forzar el Teacher a modo evaluación
        self.teacher.eval()

        # 3. Empujar TODA la política (Student, Teacher y Critic) a modo eval
        # justo al nacer. Esto obliga a cuDNN a inicializar los kernels de 
        # forma homogénea en el primer paso. El Runner.learn() ya se encargará 
        # de pasar a train() lo que necesite cuando vaya a optimizar.
        self.eval()

    def evaluate_critic(self,obs: TensorDict) -> torch.Tensor:
        """Return a scalar value estimate V(s) from the student critic.
        """
        critic_obs = self.get_student_obs(obs)
        critic_obs = self.critic_obs_normalizer(critic_obs)
        return self.critic(critic_obs)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Log-probability of ``actions`` under the current student distribution.

        :meth:`act` must be called first to populate ``self.distribution``.
        """
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        # Update student (and teacher) normalizers via parent
        super().update_normalization(obs)
        # Update critic normalizer
        if self.critic_obs_normalization:
            critic_obs = self.get_student_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    # Train / eval mode (keep teacher + teacher normalizer in eval mode)
    def train(self, mode: bool = True) -> None:
        super().train(mode)
        # Critic follows the global mode
        self.critic.train(mode)
        self.critic_obs_normalizer.train(mode)

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Load parameters, delegating teacher/student logic to the parent.
 
        Loading behaviour depends on the origin of the checkpoint:
 
        * **RL teacher checkpoint** (keys contain ``"actor"``): the parent loads
          the teacher weights from the actor parameters. Afterwards este método
          copia esos mismos pesos al student (**weight inheritance**, Fig. 2 del
          paper), de modo que el student arranca desde la solución del teacher en
          lugar de desde pesos aleatorios. El critic conserva su inicialización
          aleatoria. Retorna ``False`` (el entrenamiento no reanuda).
 
        * **D-PPO checkpoint** (keys contain ``"critic"`` and ``"student"``):
          the full state dict — student, teacher, and critic — is restored
          exactly. Returns ``True`` (training resumes).
        """
        if any("critic" in key and "teacher" not in key for key in state_dict):
            # Full D-PPO checkpoint — restore everything including the critic
            return super().load_state_dict(state_dict, strict=strict)
 
        # RL teacher checkpoint — let parent load teacher weights
        resume = super().load_state_dict(state_dict, strict=False)
 
        # ------------------------------------------------------------------
        # Weight inheritance: student actor ← teacher weights  (paper Fig. 2)
        # Both MLPs share the same architecture, so the copy is exact.
        # ------------------------------------------------------------------
        self.student.load_state_dict(self.teacher.state_dict())
 
        # Also copy the observation normalizer statistics if both are active,
        # so the student benefits from the teacher's running mean/variance.
        if self.student_obs_normalization and self.teacher_obs_normalization:
            self.student_obs_normalizer.load_state_dict(self.teacher_obs_normalizer.state_dict())
 
        print("[StudentTeacherDPPO] Weight inheritance: student initialized from teacher weights.")
        return resume