from __future__ import annotations

import argparse
import os
import shutil
from copy import deepcopy
from typing import Any

import numpy as np
import numpy.random as rd
import torch
import torch.nn as nn

from safe_battery_env import PowerNetEnv


class ReplayBuffer:
    """Circular experience replay buffer for off-policy DRL."""

    def __init__(self, max_len: int, state_dim: int | tuple[int, ...], action_dim: int, gpu_id: int = 0) -> None:
        self.now_len = 0
        self.next_idx = 0
        self.if_full = False
        self.max_len = max_len
        self.data_type = torch.float32
        self.action_dim = action_dim
        self.device = torch.device(f"cuda:{gpu_id}" if (torch.cuda.is_available() and (gpu_id >= 0)) else "cpu")

        other_dim = 1 + 1 + self.action_dim  # reward + discount_mask + action
        self.buf_other = torch.empty(size=(max_len, other_dim), dtype=self.data_type, device=self.device)

        if isinstance(state_dim, int):
            self.buf_state = torch.empty((max_len, state_dim), dtype=torch.float32, device=self.device)
        elif isinstance(state_dim, tuple):
            self.buf_state = torch.empty((max_len, *state_dim), dtype=torch.uint8, device=self.device)
        else:
            raise ValueError("state_dim must be int or tuple")

    def extend_buffer(self, state: torch.Tensor, other: torch.Tensor) -> None:
        state = state.to(self.device)
        other = other.to(self.device)
        size = len(other)
        next_idx = self.next_idx + size

        if next_idx > self.max_len:
            tail = self.max_len - self.next_idx
            self.buf_state[self.next_idx : self.max_len] = state[:tail]
            self.buf_other[self.next_idx : self.max_len] = other[:tail]
            self.if_full = True

            next_idx = next_idx - self.max_len
            self.buf_state[0:next_idx] = state[-next_idx:]
            self.buf_other[0:next_idx] = other[-next_idx:]
        else:
            self.buf_state[self.next_idx : next_idx] = state
            self.buf_other[self.next_idx : next_idx] = other
        self.next_idx = next_idx

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        max_valid = max(1, self.now_len - 1)
        indices = rd.randint(max_valid, size=batch_size)
        r_m_a = self.buf_other[indices]
        return (
            r_m_a[:, 0:1],
            r_m_a[:, 1:2],
            r_m_a[:, 2:],
            self.buf_state[indices],
            self.buf_state[indices + 1],
        )

    def update_now_len(self) -> None:
        self.now_len = self.max_len if self.if_full else self.next_idx


class Arguments:
    """Hyperparameters and runtime configuration for DF-SRL training."""

    def __init__(self, agent: Any = None, env: Any = None) -> None:
        self.agent = agent
        self.env = env
        self.plot_shadow_on = False
        self.cwd: str | None = None
        self.if_remove = False
        self.visible_gpu = "0"
        self.gpu_id = 0
        self.worker_num = 4
        self.num_threads = 8

        # Training hyperparameters
        self.num_episode = 1000
        self.gamma = 0.995
        self.learning_rate = 1e-4
        self.soft_update_tau = 1e-2

        # Network and buffer parameters
        self.net_dim = 256
        self.batch_size = 512
        self.repeat_times = 4
        self.target_step = 2000
        self.warmup_steps = 10000
        self.max_memo = 500000
        self.if_per_or_gae = False

        # Safety layer settings
        self.safety_solver = "scipy"
        self.safety_slack = 0.002

        # Exploration parameters
        self.explorate_decay = 0.999
        self.explorate_min = 0.2

        # Reproducibility & run naming
        self.random_seed_list = [2234]
        self.random_seed = 2234
        self.run_name = "test"

        # Runtime flags
        self.train = True
        self.save_network = True
        self.test_network = True
        self.save_test_data = True
        self.compare_with_pyomo = False
        self.plot_on = False
        self.update_training_data = True
        self.use_wandb = False
        self.wandb_project = "DF_SRL_ENV"

    def init_before_training(self, if_main: bool = True) -> None:
        if self.cwd is None:
            agent_name = self.agent.__class__.__name__
            self.cwd = f"./{agent_name}/{self.run_name}"

        if if_main:
            if self.if_remove:
                shutil.rmtree(self.cwd, ignore_errors=True)
                print(f"| Remove cwd: {self.cwd}")
            os.makedirs(self.cwd, exist_ok=True)

        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        torch.set_num_threads(self.num_threads)
        torch.set_default_dtype(torch.float32)

        if self.visible_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.visible_gpu)


class AgentBase:
    """Base class for continuous-control DRL agents."""

    def __init__(self) -> None:
        self.state: np.ndarray | None = None
        self.device: torch.device | None = None
        self.action_dim: int | None = None
        self.if_off_policy: bool | None = None
        self.explore_noise: float = 0.1
        self.trajectory_list: list[Any] | None = None
        self.explore_rate = 1.0
        self.criterion = torch.nn.SmoothL1Loss()

    def init(
        self,
        net_dim: int,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-4,
        _if_per_or_gae: bool = False,
        gpu_id: int = 0,
    ) -> None:
        self.device = torch.device(f"cuda:{gpu_id}" if (torch.cuda.is_available() and (gpu_id >= 0)) else "cpu")
        self.action_dim = action_dim

        self.cri = self.ClassCri(net_dim, state_dim, action_dim).to(self.device)
        self.act = self.ClassAct(net_dim, state_dim, action_dim).to(self.device) if self.ClassAct else self.cri

        self.cri_target = deepcopy(self.cri) if self.if_use_cri_target else self.cri
        self.act_target = deepcopy(self.act) if self.if_use_act_target else self.act

        self.cri_optim = torch.optim.Adam(self.cri.parameters(), learning_rate)
        self.act_optim = torch.optim.Adam(self.act.parameters(), learning_rate) if self.ClassAct else self.cri

        del self.ClassCri, self.ClassAct

    def select_action(self, state: np.ndarray) -> np.ndarray:
        states = torch.as_tensor(np.asarray(state, dtype=np.float32)[None, :], device=self.device)
        action = self.act(states)[0]
        if rd.rand() < self.explore_rate:
            action = (action + torch.randn_like(action) * self.explore_noise).clamp(-1.0, 1.0)
        return action.detach().cpu().numpy()

    def explore_env(self, env: PowerNetEnv, target_step: int, gamma: float = 0.995) -> list[tuple[np.ndarray, tuple]]:
        trajectory: list[tuple[np.ndarray, tuple]] = []
        state = env.reset()

        for _ in range(target_step):
            action = self.select_action(state)
            safe_action = env.get_safe_action(action)
            state, next_state, reward, done = env.step(safe_action)
            discount_mask = 0.0 if done else gamma
            trajectory.append((state, (reward, discount_mask, *safe_action)))
            state = env.reset() if done else next_state

        return trajectory

    @staticmethod
    def optim_update(optimizer: torch.optim.Optimizer, objective: torch.Tensor) -> None:
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()

    @staticmethod
    def soft_update(target_net: nn.Module, current_net: nn.Module, tau: float) -> None:
        for tar, cur in zip(target_net.parameters(), current_net.parameters()):
            tar.data.copy_(cur.data * tau + tar.data * (1.0 - tau))


class CriticTwin(nn.Module):
    """Twin Q-network for TD3."""

    def __init__(self, mid_dim: int, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net_sa = nn.Sequential(
            nn.Linear(state_dim + action_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, mid_dim),
            nn.ReLU(),
        )
        self.net_q1 = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.Hardswish(), nn.Linear(mid_dim, 1))
        self.net_q2 = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.Hardswish(), nn.Linear(mid_dim, 1))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        features = self.net_sa(torch.cat((state, action), dim=1))
        return self.net_q1(features)

    def get_q1_q2(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.net_sa(torch.cat((state, action), dim=1))
        return self.net_q1(features), self.net_q2(features)


class Actor(nn.Module):
    """Deterministic actor network mapping feeder states to bounded actions in [-1, 1]."""

    def __init__(self, mid_dim: int, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, mid_dim),
            nn.Hardswish(),
            nn.Linear(mid_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).tanh()

    def get_action(self, state: torch.Tensor, action_std: float) -> torch.Tensor:
        action = self.net(state).tanh()
        noise = (torch.randn_like(action) * action_std).clamp(-0.5, 0.5)
        return (action + noise).clamp(-1.0, 1.0)


class AgentTD3(AgentBase):
    """Twin Delayed Deep Deterministic Policy Gradient (TD3) agent."""

    def __init__(self) -> None:
        super().__init__()
        self.explore_noise = 0.3
        self.policy_noise = 0.1
        self.update_freq = 2
        self.if_use_cri_target = True
        self.if_use_act_target = True
        self.ClassCri = CriticTwin
        self.ClassAct = Actor

    def update_net(
        self,
        buffer: ReplayBuffer,
        batch_size: int,
        repeat_times: int,
        soft_update_tau: float,
    ) -> tuple[float, float]:
        buffer.update_now_len()
        num_updates = max(1, int(buffer.now_len / batch_size * repeat_times))
        obj_critic = torch.tensor(0.0)
        obj_actor = torch.tensor(0.0)

        for update_c in range(num_updates):
            obj_critic, state = self.get_obj_critic(buffer, batch_size)
            self.optim_update(self.cri_optim, obj_critic)

            if update_c % self.update_freq == 0:
                action_pg = self.act(state)
                obj_actor = -self.cri_target(state, action_pg).mean()
                self.optim_update(self.act_optim, obj_actor)

                self.soft_update(self.cri_target, self.cri, soft_update_tau)
                self.soft_update(self.act_target, self.act, soft_update_tau)

        return obj_critic.item() / 2.0, obj_actor.item()

    def get_obj_critic(self, buffer: ReplayBuffer, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            reward, mask, action, state, next_s = buffer.sample_batch(batch_size)
            next_a = self.act_target.get_action(next_s, self.policy_noise)
            next_q = torch.min(*self.cri_target.get_q1_q2(next_s, next_a))
            q_label = reward + mask * next_q

        q1, q2 = self.cri.get_q1_q2(state, action)
        obj_critic = self.criterion(q1, q_label) + self.criterion(q2, q_label)
        return obj_critic, state

    def _update_exploration_rate(self, explorate_decay: float, explore_rate_min: float) -> None:
        self.explore_rate = max(self.explore_rate * explorate_decay, explore_rate_min)


def update_buffer(buffer: ReplayBuffer, trajectory: list[tuple[np.ndarray, tuple]]) -> tuple[int, float]:
    """Convert collected trajectory tuples into tensors and insert them into the replay buffer."""
    ten_state = torch.as_tensor(np.asarray([item[0] for item in trajectory], dtype=np.float32))
    ary_other = torch.as_tensor(np.asarray([item[1] for item in trajectory], dtype=np.float32))
    buffer.extend_buffer(ten_state, ary_other)
    steps = int(ten_state.shape[0])
    mean_reward = float(ary_other[:, 0].mean().item())
    return steps, mean_reward


def run_training(args: Arguments) -> dict[str, list[float]]:
    """Run DF-SRL warmup data collection and TD3 training loop."""
    wandb_run = None
    if args.use_wandb:
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("wandb logging requested (--use-wandb) but wandb is not installed.") from exc
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={
                "epochs": args.num_episode,
                "batch_size": args.batch_size,
                "safety_solver": args.safety_solver,
                "safety_slack": args.safety_slack,
            },
        )
        wandb.define_metric("custom_step")

    loss_record: dict[str, list[float]] = {"critic_loss": [], "actor_loss": []}

    for seed in args.random_seed_list:
        args.random_seed = seed
        agent = AgentTD3()
        args.agent = agent
        args.init_before_training(if_main=True)

        env = PowerNetEnv(safety_solver=args.safety_solver, safety_slack=args.safety_slack)
        args.env = env
        env.init()

        agent.init(
            args.net_dim,
            env.observation_space.shape[0],
            env.action_space.shape[0],
            args.learning_rate,
            args.if_per_or_gae,
            gpu_id=args.gpu_id,
        )
        buffer = ReplayBuffer(
            max_len=args.max_memo,
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0],
            gpu_id=args.gpu_id,
        )
        agent.state = env.reset(seed=seed)

        if args.train:
            while buffer.now_len < args.warmup_steps:
                with torch.no_grad():
                    trajectory = agent.explore_env(env, args.target_step, gamma=args.gamma)
                    update_buffer(buffer, trajectory)
                    buffer.update_now_len()
                print(f"buffer: {buffer.now_len}/{args.warmup_steps}")

            for i_episode in range(args.num_episode):
                critic_loss, actor_loss = agent.update_net(
                    buffer, args.batch_size, args.repeat_times, args.soft_update_tau
                )
                agent._update_exploration_rate(args.explorate_decay, args.explorate_min)
                loss_record["critic_loss"].append(critic_loss)
                loss_record["actor_loss"].append(actor_loss)
                if wandb_run is not None:
                    wandb_run.log({"critic loss": critic_loss, "actor loss": actor_loss, "custom_step": i_episode})

        if args.save_network and args.cwd is not None:
            torch.save(agent.act.state_dict(), os.path.join(args.cwd, "actor.pth"))
            torch.save(agent.cri.state_dict(), os.path.join(args.cwd, "critic.pth"))
            print(f"Saved actor and critic checkpoints to {args.cwd}")

    if wandb_run is not None:
        wandb_run.finish()
    print("Training finished")
    return loss_record


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DistFlow Safe Reinforcement Learning (DF-SRL).")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training update episodes.")
    parser.add_argument("--target-step", type=int, default=2000, help="Environment steps per warmup rollout.")
    parser.add_argument("--warmup-steps", type=int, default=10000, help="Initial replay buffer size before training.")
    parser.add_argument("--batch-size", type=int, default=512, help="Minibatch size for TD3 updates.")
    parser.add_argument("--repeat-times", type=int, default=4, help="Gradient update multiplier.")
    parser.add_argument("--seed", type=int, default=2234, help="Random seed.")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU index (-1 for CPU).")
    parser.add_argument(
        "--safety-solver",
        type=str,
        default="scipy",
        choices=["scipy", "osqp", "gurobi", "ipopt", "pyomo"],
        help="QP solver backend for the DistFlow safety layer (default: scipy, no commercial license required).",
    )
    parser.add_argument("--safety-slack", type=float, default=0.002, help="Voltage safety margin epsilon (p.u.).")
    parser.add_argument("--run-name", type=str, default="test", help="Run subdirectory name.")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving.")
    parser.add_argument("--use-wandb", action="store_true", help="Enable optional Weights & Biases logging.")
    return parser


if __name__ == "__main__":
    cli = build_arg_parser().parse_args()
    cfg = Arguments()
    cfg.num_episode = cli.episodes
    cfg.target_step = cli.target_step
    cfg.warmup_steps = cli.warmup_steps
    cfg.batch_size = cli.batch_size
    cfg.repeat_times = cli.repeat_times
    cfg.random_seed_list = [cli.seed]
    cfg.gpu_id = cli.gpu_id
    cfg.safety_solver = cli.safety_solver
    cfg.safety_slack = cli.safety_slack
    cfg.run_name = cli.run_name
    cfg.save_network = not cli.no_save
    cfg.use_wandb = cli.use_wandb
    run_training(cfg)
