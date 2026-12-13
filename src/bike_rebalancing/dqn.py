"""Masked DQN with a target network and Huber regression."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


torch.set_num_threads(1)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_mask = np.zeros((capacity, n_actions), dtype=np.bool_)
        self.idx = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        slot = self.idx
        self.obs[slot] = obs
        self.next_obs[slot] = next_obs
        self.actions[slot] = int(action)
        self.rewards[slot] = np.float32(reward)
        self.dones[slot] = np.float32(done)
        self.next_mask[slot] = next_mask
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        choice = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[choice],
            "actions": self.actions[choice],
            "rewards": self.rewards[choice],
            "next_obs": self.next_obs[choice],
            "dones": self.dones[choice],
            "next_mask": self.next_mask[choice],
        }

    def state_dict(self) -> dict:
        return {
            "obs": self.obs,
            "next_obs": self.next_obs,
            "actions": self.actions,
            "rewards": self.rewards,
            "dones": self.dones,
            "next_mask": self.next_mask,
            "idx": self.idx,
            "size": self.size,
        }

    def load_state_dict(self, state: dict) -> None:
        self.obs[:] = state["obs"]
        self.next_obs[:] = state["next_obs"]
        self.actions[:] = state["actions"]
        self.rewards[:] = state["rewards"]
        self.dones[:] = state["dones"]
        self.next_mask[:] = state["next_mask"]
        self.idx = int(state["idx"])
        self.size = int(state["size"])


def masked_max(q_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max Q over legal actions. `mask` is true where the action is legal."""
    filled = q_values.masked_fill(~mask, -1.0e9)
    return filled.max(dim=1).values


def td_targets(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    next_q: torch.Tensor,
    next_mask: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """One-step target. Terminal states contribute the reward only."""
    bootstrap = masked_max(next_q, next_mask)
    return rewards + float(gamma) * (1.0 - dones) * bootstrap


def epsilon_at(step: int, total_steps: int, decay_frac: float, eps_start: float, eps_end: float) -> float:
    """Linear decay from `eps_start` to `eps_end` over the first decay fraction of steps."""
    decay_steps = max(1, int(round(decay_frac * total_steps)))
    fraction = min(1.0, step / decay_steps)
    return float(eps_start + (eps_end - eps_start) * fraction)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int,
        lr: float,
        gamma: float,
        grad_clip: float,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.gamma = float(gamma)
        self.grad_clip = float(grad_clip)
        self.net = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.sync_target()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.opt_steps = 0

    def sync_target(self) -> None:
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval()

    def greedy(self, obs: np.ndarray, mask: np.ndarray) -> int:
        self.net.eval()
        with torch.no_grad():
            q_values = self.net(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))[0]
            legal = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            q_values = q_values.masked_fill(~legal, -1.0e9)
            return int(torch.argmax(q_values).item())

    def act(self, obs: np.ndarray, mask: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        if float(rng.random()) < epsilon:
            legal = np.flatnonzero(mask)
            if len(legal) == 0:
                raise RuntimeError("Every action is illegal.")
            return int(rng.choice(legal))
        return self.greedy(obs, mask)

    def update(self, batch: dict[str, np.ndarray]) -> float:
        self.net.train()
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
        next_mask = torch.as_tensor(batch["next_mask"], dtype=torch.bool, device=self.device)
        q_values = self.net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_obs)
            target = td_targets(rewards, dones, next_q, next_mask, self.gamma)
        loss = F.smooth_l1_loss(q_values, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
        self.opt.step()
        self.opt_steps += 1
        return float(loss.item())
