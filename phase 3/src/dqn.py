"""
Cooperative Multi-Agent Double Deep Q-Network (Double DQN).

Implements decentralized Q-networks operating on per-agent cooperative
observations (local + connected neighbor summaries) with mask-aware
action selection, target networks with Polyak soft updates, Huber loss,
and explicit `terminated` Bellman bootstrapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.agents import MultiAgentSystem


class QNetwork(nn.Module):
    """Multi-layer perceptron approximating Q(s, a) for discrete signal phases."""

    def __init__(self, input_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity circular experience replay buffer for one DQN agent."""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.next_masks = np.ones((self.capacity, self.num_actions), dtype=np.float32)

        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        next_mask: Optional[np.ndarray] = None,
    ) -> None:
        idx = self._ptr
        self.obs[idx] = obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = next_obs
        self.terminated[idx] = 1.0 if terminated else 0.0
        if next_mask is not None:
            self.next_masks[idx] = np.asarray(next_mask, dtype=np.float32)
        else:
            self.next_masks[idx] = 1.0

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: Optional[np.random.Generator] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        gen = rng if rng is not None else np.random.default_rng()
        indices = gen.integers(0, self._size, size=batch_size)
        return (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.terminated[indices],
            self.next_masks[indices],
        )


class CooperativeDQNAgent:
    """Single-junction Double DQN agent using cooperative observations."""

    def __init__(
        self,
        agent_id: str,
        obs_dim: int,
        num_actions: int = 2,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.01,
        batch_size: int = 64,
        buffer_capacity: int = 25000,
        device: str = "cpu",
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.device = torch.device(device)
        self.feature_names = list(feature_names) if feature_names is not None else []

        self.online_net = QNetwork(self.obs_dim, self.num_actions, self.hidden_dim).to(self.device)
        self.target_net = QNetwork(self.obs_dim, self.num_actions, self.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(self.buffer_capacity, self.obs_dim, self.num_actions)

    @torch.no_grad()
    def get_q_values(self, obs: np.ndarray) -> np.ndarray:
        """Return raw Q-values [Q(s, 0), Q(s, 1)] as float32 numpy array."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.online_net(obs_t).squeeze(0).cpu().numpy()
        return q_vals.astype(np.float32)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """Select a valid action via mask-aware epsilon-greedy exploration."""
        gen = rng if rng is not None else np.random.default_rng()
        if action_mask is not None:
            valid = [i for i in range(self.num_actions) if int(action_mask[i]) == 1]
            if len(valid) == 1:
                return int(valid[0])
        else:
            valid = list(range(self.num_actions))

        if float(gen.random()) < epsilon:
            return int(gen.choice(valid))

        q_vals = self.get_q_values(obs).copy()
        if action_mask is not None:
            for a in range(self.num_actions):
                if int(action_mask[a]) == 0:
                    q_vals[a] = -1e9
        return int(np.argmax(q_vals))

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        next_mask: Optional[np.ndarray] = None,
    ) -> None:
        self.replay_buffer.add(obs, action, reward, next_obs, terminated, next_mask)

    def update(self, rng: Optional[np.random.Generator] = None) -> Optional[float]:
        """Perform one Double DQN gradient step and Polyak target update."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs_b, act_b, rew_b, next_obs_b, term_b, next_mask_b = self.replay_buffer.sample(
            self.batch_size, rng=rng
        )

        obs_t = torch.as_tensor(obs_b, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_b, dtype=torch.int64, device=self.device).unsqueeze(1)
        rew_t = torch.as_tensor(rew_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs_t = torch.as_tensor(next_obs_b, dtype=torch.float32, device=self.device)
        term_t = torch.as_tensor(term_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_mask_t = torch.as_tensor(next_mask_b, dtype=torch.float32, device=self.device)

        current_q = self.online_net(obs_t).gather(1, act_t)

        with torch.no_grad():
            next_online_q = self.online_net(next_obs_t)
            next_online_q = next_online_q.masked_fill(next_mask_t == 0, -1e9)
            best_next_actions = next_online_q.argmax(dim=1, keepdim=True)
            next_target_q = self.target_net(next_obs_t).gather(1, best_next_actions)
            target_q = rew_t + self.gamma * (1.0 - term_t) * next_target_q

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        with torch.no_grad():
            for target_p, online_p in zip(
                self.target_net.parameters(), self.online_net.parameters()
            ):
                target_p.data.mul_(1.0 - self.tau).add_(self.tau * online_p.data)

        return float(loss.item())


class MultiAgentDQN:
    """Coordinator managing five CooperativeDQNAgent instances."""

    def __init__(
        self,
        mas: Optional[MultiAgentSystem] = None,
        agent_specs: Optional[Dict[str, dict]] = None,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.01,
        batch_size: int = 64,
        buffer_capacity: int = 25000,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.device = str(device)
        self.rng = np.random.default_rng(int(seed))

        if mas is not None:
            agent_specs = {
                aid: {
                    "obs_dim": agent.cooperative_dim,
                    "num_actions": agent.num_actions,
                    "feature_names": agent.cooperative_feature_names,
                }
                for aid, agent in mas.agents.items()
            }
        elif agent_specs is None:
            raise ValueError("Provide either `mas` or `agent_specs` to initialize MultiAgentDQN.")

        self.agent_specs = agent_specs
        self.agents: Dict[str, CooperativeDQNAgent] = {
            aid: CooperativeDQNAgent(
                agent_id=aid,
                obs_dim=spec["obs_dim"],
                num_actions=spec["num_actions"],
                hidden_dim=self.hidden_dim,
                lr=self.lr,
                gamma=self.gamma,
                tau=self.tau,
                batch_size=self.batch_size,
                buffer_capacity=self.buffer_capacity,
                device=self.device,
                feature_names=spec.get("feature_names", []),
            )
            for aid, spec in agent_specs.items()
        }

    def select_actions(
        self,
        coop_obs: Dict[str, np.ndarray],
        action_masks: Optional[Dict[str, np.ndarray]] = None,
        epsilon: float = 0.0,
    ) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for aid, agent in self.agents.items():
            mask = action_masks.get(aid) if action_masks is not None else None
            actions[aid] = agent.select_action(
                coop_obs[aid], action_mask=mask, epsilon=epsilon, rng=self.rng
            )
        return actions

    def store_transitions(
        self,
        coop_obs: Dict[str, np.ndarray],
        actions: Dict[str, int],
        rewards: Dict[str, float],
        next_coop_obs: Dict[str, np.ndarray],
        terminated: bool,
        next_action_masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        for aid, agent in self.agents.items():
            n_mask = next_action_masks.get(aid) if next_action_masks is not None else None
            agent.store_transition(
                obs=coop_obs[aid],
                action=actions[aid],
                reward=rewards[aid],
                next_obs=next_coop_obs[aid],
                terminated=terminated,
                next_mask=n_mask,
            )

    def update_all(self) -> Dict[str, Optional[float]]:
        return {aid: agent.update(rng=self.rng) for aid, agent in self.agents.items()}

    def get_policy_fns(
        self, epsilon: float = 0.0
    ) -> Dict[str, Callable[[np.ndarray, Optional[np.ndarray]], int]]:
        """Return per-agent policy callables compatible with MultiAgentSystem.select_joint_actions."""
        return {
            aid: (
                lambda obs, mask, ag=agent, eps=epsilon: ag.select_action(
                    obs, action_mask=mask, epsilon=eps, rng=self.rng
                )
            )
            for aid, agent in self.agents.items()
        }

    def save_checkpoint(self, path: Path | str, metadata: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": "Cooperative Multi-Agent Double DQN",
            "hyperparameters": {
                "hidden_dim": self.hidden_dim,
                "lr": self.lr,
                "gamma": self.gamma,
                "tau": self.tau,
                "batch_size": self.batch_size,
                "buffer_capacity": self.buffer_capacity,
            },
            "agent_specs": self.agent_specs,
            "online_state_dicts": {
                aid: ag.online_net.state_dict() for aid, ag in self.agents.items()
            },
            "target_state_dicts": {
                aid: ag.target_net.state_dict() for aid, ag in self.agents.items()
            },
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path | str, device: str = "cpu", seed: int = 42
    ) -> "MultiAgentDQN":
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        hp = payload["hyperparameters"]
        instance = cls(
            agent_specs=payload["agent_specs"],
            hidden_dim=hp["hidden_dim"],
            lr=hp["lr"],
            gamma=hp["gamma"],
            tau=hp["tau"],
            batch_size=hp["batch_size"],
            buffer_capacity=hp["buffer_capacity"],
            device=device,
            seed=seed,
        )
        for aid, ag in instance.agents.items():
            ag.online_net.load_state_dict(payload["online_state_dicts"][aid])
            ag.target_net.load_state_dict(payload["target_state_dicts"][aid])
        return instance
