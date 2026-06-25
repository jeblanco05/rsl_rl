from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque
from tensordict import TensorDict

import rsl_rl
from rsl_rl.algorithms import DPPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import StudentTeacherRecurrent, StudentTeacherDPPO
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_obs_groups, store_code_state


class DPPORunner(OnPolicyRunner):
    """On-policy runner for the Distillation-PPO (D-PPO) algorithm.

    D-PPO trains a student policy that simultaneously:
      - Imitates a frozen teacher via a distillation (behavior cloning) loss.
      - Continues to improve via PPO rewards in a POMDP.

    The runner inherits infrastructure (multi-GPU, logging, save/load) from
    :class:`OnPolicyRunner` and overrides algorithm construction and the
    ``learn`` / ``log`` methods to handle the combined loss.

    Reference:
        Zhang et al., "Distillation-PPO: A Novel Two-Stage Reinforcement Learning
        Framework for Humanoid Robot Perceptive Locomotion", IROS 2025.
    """

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        print("-------- INNIT DPPORUNNER ---------")
        
        # 1. Resolver los grupos de observaciones antes de pasarlos al padre
        obs = env.get_observations()
        train_cfg["obs_groups"] = resolve_obs_groups(
            obs, train_cfg.get("obs_groups", {}), default_sets=["teacher"]
        )
        
        # 2. Llamada crítica al padre. Esto inicializa todo el sistema de logs y llama a self._construct_algorithm()
        super().__init__(env=env, train_cfg=train_cfg, log_dir=log_dir, device=device)
        
        # 3. Variables adicionales propias de D-PPO
        self.git_status_repos = [rsl_rl.__file__]
        print("END INIT DPPORUNNER")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        print("Starting learn rsl-rl")
        # Initialise writer
        self._prepare_logging_writer()
        #print("PPO 1")

        # Guard: teacher weights must be loaded before training
        if not self.alg.policy.loaded_teacher:
            raise ValueError(
                "Teacher model parameters not loaded. "
                "Please call runner.load() with a teacher checkpoint before calling learn()."
            )
        #print("PPO 2")
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        #print("PPO 3")
        obs = self.env.get_observations().to(self.device)
        self.train_mode()
        #print("PPO 4")
        # Book-keeping buffers
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Sync parameters across GPUs
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
        #print("PPO 5")
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        #print("Starting loop")
        for it in range(start_iter, tot_iter):
            start = time.time()
            #print("PPO 5.1 it: ",it)
            # ---- Rollout ----
            with torch.inference_mode():
                #print("PPO 5.2")
                for sp in range(self.num_steps_per_env):
                    #print("PPO 5.3 step: ",sp)
                    actions = self.alg.act(obs)

                    #torch.cuda.synchronize()
                    
                    #print("PPO 5.4")
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    #print("PPO 5.5")
                    obs, rewards, dones = (
                        obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    #print("PPO 6")
                    self.alg.process_env_step(obs, rewards, dones, extras)

                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                collection_time = time.time() - start
                start = time.time()
                #print("PPO 7")
                # Compute GAE returns
                self.alg.compute_returns(obs)
            #print("PPO 8")
            # ---- Policy update ----
            loss_dict = self.alg.update()
            #print("PPO 9")
            learn_time = time.time() - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                self.log(locals())
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            ep_infos.clear()

            if it == start_iter and not self.disable_logs:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)
            #print("PPO 10")
        # Final checkpoint
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar(
                "Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"]
            )
            if self.logger_type != "wandb":
                self.writer.add_scalar(
                    "Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time
                )
                self.writer.add_scalar(
                    "Train/mean_episode_length/time",
                    statistics.mean(locs["lenbuffer"]),
                    self.tot_time,
                )

        str_header = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "
        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{"#" * width}\n"""
                f"""{str_header.center(width, " ")}\n\n"""
                f"""{"Computation:":>{pad}} {fps:.0f} steps/s"""
                f""" (collection: {locs["collection_time"]:.3f}s,"""
                f""" learning {locs["learn_time"]:.3f}s)\n"""
                f"""{"Mean action noise std:":>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f"Mean {key} loss:":>{pad}} {value:.4f}\n"""
            log_string += f"""{"Mean reward:":>{pad}} {statistics.mean(locs["rewbuffer"]):.2f}\n"""
            log_string += f"""{"Mean episode length:":>{pad}} {statistics.mean(locs["lenbuffer"]):.2f}\n"""
        else:
            log_string = (
                f"""{"#" * width}\n"""
                f"""{str_header.center(width, " ")}\n\n"""
                f"""{"Computation:":>{pad}} {fps:.0f} steps/s"""
                f""" (collection: {locs["collection_time"]:.3f}s,"""
                f""" learning {locs["learn_time"]:.3f}s)\n"""
                f"""{"Mean action noise std:":>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Total timesteps:":>{pad}} {self.tot_timesteps}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Time elapsed:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{"ETA:":>{pad}} {
                time.strftime(
                    "%H:%M:%S",
                    time.gmtime(
                        self.tot_time
                        / (locs["it"] - locs["start_iter"] + 1)
                        * (locs["start_iter"] + locs["num_learning_iterations"] - locs["it"])
                    ),
                )
            }\n"""
        )
        print(log_string)

    def _construct_algorithm(self, obs: TensorDict) -> DPPO:
        """Construct the D-PPO algorithm with a StudentTeacher policy."""
        print("Starting contruct algoritm rsl-rl")
        # Build student-teacher policy
        student_teacher_class = eval(self.policy_cfg.pop("class_name"))
        policy: StudentTeacherDPPO = student_teacher_class(
            obs,
            self.cfg["obs_groups"],
            self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)

        # Build D-PPO algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        alg: DPPO = alg_class(
            policy,
            device=self.device,
            **self.alg_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

        # Initialise rollout storage with RL fields (values, log_prob, etc.)
        # plus privileged_actions for distillation (handled via "dppo" type)
        alg.init_storage(
            "dppo",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )
        print("Finish contruct algoritm rsl-rl")
        return alg