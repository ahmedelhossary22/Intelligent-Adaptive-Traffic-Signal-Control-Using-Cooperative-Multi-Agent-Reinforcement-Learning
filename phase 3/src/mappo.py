"""
Centralized Training with Decentralized Execution (CTDE) Multi-Agent PPO (MAPPO).

Implements:
- Decentralized Actor networks operating on per-agent cooperative observations
  (local + connected neighbor summaries) with action-mask enforcement.
- Centralized Critic networks operating on the 61-dimensional global network state
  during training.
- Generalized Advantage Estimation (GAE) with explicit `terminated` vs `truncated`
  bootstrapping across multi-episode rollouts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from src.agents import MultiAgentSystem


def _init_orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorNetwork(nn.Module):
    """Decentralized policy network mapping cooperative observation -> action logits."""

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _init_orthogonal(nn.Linear(obs_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_dim, num_actions), gain=0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CentralizedCritic(nn.Module):
    """Centralized value network mapping global network state -> scalar V(s_global)."""

    def __init__(self, global_obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _init_orthogonal(nn.Linear(global_obs_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, global_x: torch.Tensor) -> torch.Tensor:
        return self.net(global_x)


class RolloutBuffer:
    """On-policy rollout buffer supporting multi-episode trajectories with truncation bootstrap."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.coop_obs: List[np.ndarray] = []
        self.global_obs: List[np.ndarray] = []
        self.actions: List[int] = []
        self.action_masks: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.terminated: List[bool] = []
        self.truncated: List[bool] = []
        self.bootstrap_values: List[float] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        coop_obs: np.ndarray,
        global_obs: np.ndarray,
        action: int,
        action_mask: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        terminated: bool,
        truncated: bool,
        bootstrap_value: float = 0.0,
    ) -> None:
        self.coop_obs.append(np.asarray(coop_obs, dtype=np.float32))
        self.global_obs.append(np.asarray(global_obs, dtype=np.float32))
        self.actions.append(int(action))
        self.action_masks.append(np.asarray(action_mask, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))
        self.bootstrap_values.append(float(bootstrap_value))

    def compute_gae(
        self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(n)):
            if self.terminated[t]:
                next_val = 0.0
                gae = 0.0
                delta = self.rewards[t] + gamma * next_val - self.values[t]
                gae = delta
            elif self.truncated[t]:
                # Episode hit step limit: bootstrap from terminal critic value, reset GAE trace
                next_val = self.bootstrap_values[t]
                delta = self.rewards[t] + gamma * next_val - self.values[t]
                gae = delta
            else:
                next_val = last_value if t == n - 1 else self.values[t + 1]
                delta = self.rewards[t] + gamma * next_val - self.values[t]
                gae = delta + gamma * gae_lambda * gae

            advantages[t] = gae

        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return advantages, returns


class MAPPOAgent:
    """Single-junction CTDE MAPPO agent (decentralized actor + centralized critic)."""

    def __init__(
        self,
        agent_id: str,
        coop_dim: int,
        global_obs_dim: int,
        num_actions: int = 2,
        hidden_dim: int = 128,
        actor_lr: float = 5e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        ppo_epochs: int = 6,
        mini_batch_size: int = 64,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.agent_id = agent_id
        self.coop_dim = int(coop_dim)
        self.global_obs_dim = int(global_obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.ppo_epochs = int(ppo_epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.device = torch.device(device)
        self.feature_names = list(feature_names) if feature_names is not None else []

        self.actor = ActorNetwork(self.coop_dim, self.num_actions, self.hidden_dim).to(self.device)
        self.critic = CentralizedCritic(self.global_obs_dim, self.hidden_dim).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)
        self.buffer = RolloutBuffer()

    def _masked_logits(self, logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return logits
        return logits.masked_fill(mask == 0, -1e8)

    @torch.no_grad()
    def get_action_probs(
        self, coop_obs: np.ndarray, action_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return masked action probabilities [P(0), P(1)] for inspection and XAI."""
        obs_t = torch.as_tensor(coop_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = (
            torch.as_tensor(action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
            if action_mask is not None
            else None
        )
        logits = self._masked_logits(self.actor(obs_t), mask_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs.astype(np.float32)

    @torch.no_grad()
    def select_action(
        self,
        coop_obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Tuple[int, float]:
        """Select a valid action using the decentralized actor network."""
        obs_t = torch.as_tensor(coop_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = (
            torch.as_tensor(action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
            if action_mask is not None
            else None
        )
        logits = self._masked_logits(self.actor(obs_t), mask_t)
        dist = Categorical(logits=logits)
        if deterministic:
            action_t = torch.argmax(logits, dim=-1)
        else:
            action_t = dist.sample()
        log_prob = float(dist.log_prob(action_t).item())
        return int(action_t.item()), log_prob

    @torch.no_grad()
    def evaluate_value(self, global_obs: np.ndarray) -> float:
        """Evaluate centralized state value V(s_global)."""
        g_t = torch.as_tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(g_t).squeeze().item())

    def update(
        self, last_value: float = 0.0, rng: Optional[np.random.Generator] = None
    ) -> Dict[str, float]:
        """Run PPO clipped surrogate updates on the collected rollout buffer."""
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}

        advantages, returns = self.buffer.compute_gae(
            last_value=last_value, gamma=self.gamma, gae_lambda=self.gae_lambda
        )
        adv_std = float(np.std(advantages))
        if adv_std > 1e-8:
            advantages = (advantages - float(np.mean(advantages))) / (adv_std + 1e-8)

        coop_obs_t = torch.as_tensor(np.array(self.buffer.coop_obs), dtype=torch.float32, device=self.device)
        global_obs_t = torch.as_tensor(np.array(self.buffer.global_obs), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(np.array(self.buffer.actions), dtype=torch.int64, device=self.device)
        masks_t = torch.as_tensor(np.array(self.buffer.action_masks), dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(np.array(self.buffer.log_probs), dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device).unsqueeze(1)

        n = len(self.buffer)
        gen = rng if rng is not None else np.random.default_rng()

        p_losses, v_losses, entropies, kls, clip_fracs = [], [], [], [], []

        for _ in range(self.ppo_epochs):
            perm = gen.permutation(n)
            for start in range(0, n, self.mini_batch_size):
                mb_idx = perm[start : start + self.mini_batch_size]
                mb_idx_t = torch.as_tensor(mb_idx, dtype=torch.int64, device=self.device)

                logits = self._masked_logits(self.actor(coop_obs_t[mb_idx_t]), masks_t[mb_idx_t])
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_t[mb_idx_t])

                # Only free decision steps (both actions valid) have non-zero policy/entropy gradient
                free_mask = masks_t[mb_idx_t].sum(dim=-1) > 1.5
                if bool(free_mask.any()):
                    entropy = dist.entropy()[free_mask].mean()
                    ratio = torch.exp(new_log_probs[free_mask] - old_log_probs_t[mb_idx_t][free_mask])
                    mb_adv = adv_t[mb_idx_t][free_mask]
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv
                    policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                    with torch.no_grad():
                        approx_kl = (old_log_probs_t[mb_idx_t][free_mask] - new_log_probs[free_mask]).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()
                else:
                    entropy = dist.entropy().mean()
                    ratio = torch.exp(new_log_probs - old_log_probs_t[mb_idx_t])
                    mb_adv = adv_t[mb_idx_t]
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv
                    policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                    with torch.no_grad():
                        approx_kl = (old_log_probs_t[mb_idx_t] - new_log_probs).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()

                values_pred = self.critic(global_obs_t[mb_idx_t])
                value_loss = self.value_loss_coef * nn.functional.mse_loss(values_pred, ret_t[mb_idx_t])

                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(approx_kl))
                clip_fracs.append(float(clip_frac))

        self.buffer.clear()
        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
        }


class MultiAgentPPO:
    """Coordinator managing five CTDE MAPPOAgent instances."""

    def __init__(
        self,
        mas: Optional[MultiAgentSystem] = None,
        agent_specs: Optional[Dict[str, dict]] = None,
        global_obs_dim: Optional[int] = None,
        hidden_dim: int = 128,
        actor_lr: float = 5e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        ppo_epochs: int = 6,
        mini_batch_size: int = 64,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.ppo_epochs = int(ppo_epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.device = str(device)
        self.rng = np.random.default_rng(int(seed))

        if mas is not None:
            global_obs_dim = mas.env.global_obs_dim
            agent_specs = {
                aid: {
                    "coop_dim": agent.cooperative_dim,
                    "num_actions": agent.num_actions,
                    "feature_names": agent.cooperative_feature_names,
                }
                for aid, agent in mas.agents.items()
            }
        elif agent_specs is None or global_obs_dim is None:
            raise ValueError("Provide `mas` or both `agent_specs` and `global_obs_dim`.")

        self.global_obs_dim = int(global_obs_dim)
        self.agent_specs = agent_specs
        self.agents: Dict[str, MAPPOAgent] = {
            aid: MAPPOAgent(
                agent_id=aid,
                coop_dim=spec["coop_dim"],
                global_obs_dim=self.global_obs_dim,
                num_actions=spec["num_actions"],
                hidden_dim=self.hidden_dim,
                actor_lr=self.actor_lr,
                critic_lr=self.critic_lr,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                clip_epsilon=self.clip_epsilon,
                ppo_epochs=self.ppo_epochs,
                mini_batch_size=self.mini_batch_size,
                entropy_coef=self.entropy_coef,
                value_loss_coef=self.value_loss_coef,
                max_grad_norm=self.max_grad_norm,
                device=self.device,
                feature_names=spec.get("feature_names", []),
            )
            for aid, spec in agent_specs.items()
        }

    def select_actions(
        self,
        coop_obs: Dict[str, np.ndarray],
        action_masks: Optional[Dict[str, np.ndarray]] = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        actions: Dict[str, int] = {}
        log_probs: Dict[str, float] = {}
        for aid, agent in self.agents.items():
            mask = action_masks.get(aid) if action_masks is not None else None
            act, lp = agent.select_action(coop_obs[aid], action_mask=mask, deterministic=deterministic)
            actions[aid] = act
            log_probs[aid] = lp
        return actions, log_probs

    def evaluate_values(self, global_obs: np.ndarray) -> Dict[str, float]:
        return {aid: agent.evaluate_value(global_obs) for aid, agent in self.agents.items()}

    def store_step(
        self,
        coop_obs: Dict[str, np.ndarray],
        global_obs: np.ndarray,
        actions: Dict[str, int],
        action_masks: Dict[str, np.ndarray],
        log_probs: Dict[str, float],
        rewards: Dict[str, float],
        values: Dict[str, float],
        terminated: bool,
        truncated: bool,
        bootstrap_values: Optional[Dict[str, float]] = None,
    ) -> None:
        for aid, agent in self.agents.items():
            b_val = bootstrap_values[aid] if bootstrap_values is not None else 0.0
            agent.buffer.add(
                coop_obs=coop_obs[aid],
                global_obs=global_obs,
                action=actions[aid],
                action_mask=action_masks[aid],
                log_prob=log_probs[aid],
                reward=rewards[aid],
                value=values[aid],
                terminated=terminated,
                truncated=truncated,
                bootstrap_value=b_val,
            )

    def update_all(
        self, last_values: Optional[Dict[str, float]] = None
    ) -> Dict[str, Dict[str, float]]:
        stats: Dict[str, Dict[str, float]] = {}
        for aid, agent in self.agents.items():
            lv = last_values[aid] if last_values is not None else 0.0
            stats[aid] = agent.update(last_value=lv, rng=self.rng)
        return stats

    def get_policy_fns(
        self, deterministic: bool = True
    ) -> Dict[str, Callable[[np.ndarray, Optional[np.ndarray]], int]]:
        """Return decentralized actor callables compatible with MultiAgentSystem.select_joint_actions."""
        return {
            aid: (
                lambda obs, mask, ag=agent, det=deterministic: ag.select_action(
                    obs, action_mask=mask, deterministic=det
                )[0]
            )
            for aid, agent in self.agents.items()
        }

    def save_checkpoint(self, path: Path | str, metadata: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": "CTDE Multi-Agent PPO (MAPPO)",
            "global_obs_dim": self.global_obs_dim,
            "hyperparameters": {
                "hidden_dim": self.hidden_dim,
                "actor_lr": self.actor_lr,
                "critic_lr": self.critic_lr,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_epsilon": self.clip_epsilon,
                "ppo_epochs": self.ppo_epochs,
                "mini_batch_size": self.mini_batch_size,
                "entropy_coef": self.entropy_coef,
                "value_loss_coef": self.value_loss_coef,
                "max_grad_norm": self.max_grad_norm,
            },
            "agent_specs": self.agent_specs,
            "actor_state_dicts": {
                aid: ag.actor.state_dict() for aid, ag in self.agents.items()
            },
            "critic_state_dicts": {
                aid: ag.critic.state_dict() for aid, ag in self.agents.items()
            },
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path | str, device: str = "cpu", seed: int = 42
    ) -> "MultiAgentPPO":
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        hp = payload["hyperparameters"]
        instance = cls(
            agent_specs=payload["agent_specs"],
            global_obs_dim=payload["global_obs_dim"],
            hidden_dim=hp["hidden_dim"],
            actor_lr=hp["actor_lr"],
            critic_lr=hp["critic_lr"],
            gamma=hp["gamma"],
            gae_lambda=hp["gae_lambda"],
            clip_epsilon=hp["clip_epsilon"],
            ppo_epochs=hp["ppo_epochs"],
            mini_batch_size=hp["mini_batch_size"],
            entropy_coef=hp["entropy_coef"],
            value_loss_coef=hp["value_loss_coef"],
            max_grad_norm=hp["max_grad_norm"],
            device=device,
            seed=seed,
        )
        for aid, ag in instance.agents.items():
            ag.actor.load_state_dict(payload["actor_state_dicts"][aid])
            ag.critic.load_state_dict(payload["critic_state_dicts"][aid])
        return instance
