"""
Multi-Agent System Architecture for Cooperative Adaptive Traffic Signal Control.

Defines `TrafficSignalAgent` and `MultiAgentSystem` with:
- Topology-derived neighbor communication (connected SUMO junctions only)
- Local and cooperative observation spaces (`BoxSpace`) and discrete action spaces
- Cooperative backpressure/queue-balancing and learned-policy action interfaces
- Centralized Training with Decentralized Execution (CTDE) data routing
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional
import numpy as np
import pandas as pd

from src.env import BoxSpace, DiscreteSpace, MultiAgentSumoEnv

NEIGHBOR_MESSAGE_FEATURES: List[str] = [
    "queue_mean",
    "wait_mean",
    "vehicles_mean",
    "current_phase",
]
NEIGHBOR_MSG_DIM: int = len(NEIGHBOR_MESSAGE_FEATURES)


class TrafficSignalAgent:
    """
    Cooperative traffic signal control agent managing one signalized SUMO junction.

    Explicitly declares:
    - Role & connected neighbor junctions
    - Local state space (`local_state_space`, shape 11 or 14)
    - Cooperative state space (`cooperative_state_space`, shape 15 or 30 = local + neighbor messages)
    - Discrete action space (`DiscreteSpace`, 2 green phases)
    - Reward specification (`reward_spec` dict with bounded local, shared, and cooperative formulas)
    """

    def __init__(
        self,
        agent_id: str,
        tls_id: str,
        role: str,
        neighbors: List[str],
        incoming_edges: List[str],
        outgoing_edges: List[str],
        phase_green_edges: Dict[int, List[str]],
        state_space: BoxSpace,
        action_space: DiscreteSpace,
        reward_spec: dict,
        incoming_edge_sources: Optional[Dict[str, str]] = None,
    ) -> None:
        self.agent_id = agent_id
        self.tls_id = tls_id
        self.role = role
        self.neighbors = sorted(neighbors)
        self.incoming_edges = list(incoming_edges)
        self.outgoing_edges = list(outgoing_edges)
        self.incoming_edge_sources: Dict[str, str] = (
            dict(incoming_edge_sources) if incoming_edge_sources is not None else {}
        )
        self.phase_green_edges = {k: list(v) for k, v in phase_green_edges.items()}

        # Incoming edge indices controlled by Action 0 vs Action 1
        g0 = set(self.phase_green_edges.get(0, []))
        g1 = set(self.phase_green_edges.get(1, []))
        if g0.isdisjoint(g1) and g0 and g1:
            # 4-way intersection (e.g. B1): disjoint N-S vs E-W movements
            self._phase0_indices = [i for i, e in enumerate(self.incoming_edges) if e in g0]
            self._phase1_indices = [i for i, e in enumerate(self.incoming_edges) if e in g1]
        else:
            # 3-way T-junction: main arterial (g0) vs stem approach (g1 - g0)
            self._phase0_indices = [i for i, e in enumerate(self.incoming_edges) if e in g0]
            self._phase1_indices = [i for i, e in enumerate(self.incoming_edges) if e in (g1 - g0)]
            if not self._phase1_indices:
                self._phase1_indices = [i for i, e in enumerate(self.incoming_edges) if e in g1]

        # Formal RL space declarations (local + cooperative)
        self.local_state_space = state_space
        self.state_space = state_space
        self.observation_dim = int(state_space.shape[0])
        self.feature_names = list(state_space.feature_names)

        self.cooperative_feature_names: List[str] = list(self.feature_names) + [
            f"nbr_{nbr}_{feat}"
            for nbr in self.neighbors
            for feat in NEIGHBOR_MESSAGE_FEATURES
        ]
        self.cooperative_dim: int = len(self.cooperative_feature_names)
        self.cooperative_state_space: BoxSpace = BoxSpace(
            low=0.0,
            high=1.0,
            shape=(self.cooperative_dim,),
            dtype=np.float32,
            feature_names=self.cooperative_feature_names,
        )

        self.action_space = action_space
        self.num_actions = int(action_space.n)
        self.reward_spec = dict(reward_spec)

        # Runtime state
        self.observation = np.zeros(self.observation_dim, dtype=np.float32)
        self.received_messages: Dict[str, np.ndarray] = {
            nbr: np.zeros(NEIGHBOR_MSG_DIM, dtype=np.float32) for nbr in self.neighbors
        }
        self.cooperative_observation = np.zeros(self.cooperative_dim, dtype=np.float32)
        self.last_action: Optional[int] = None
        self.latest_local_reward: float = 0.0
        self.latest_coop_reward: float = 0.0
        self.episode_local_reward: float = 0.0
        self.episode_coop_reward: float = 0.0
        self.interaction_count: int = 0
        self.switch_count: int = 0

    def reset_episode_statistics(self) -> None:
        """Reset per-episode tracking counters, observations, and message buffers."""
        self.observation = np.zeros(self.observation_dim, dtype=np.float32)
        self.received_messages = {
            nbr: np.zeros(NEIGHBOR_MSG_DIM, dtype=np.float32) for nbr in self.neighbors
        }
        self.cooperative_observation = np.zeros(self.cooperative_dim, dtype=np.float32)
        self.last_action = None
        self.latest_local_reward = 0.0
        self.latest_coop_reward = 0.0
        self.episode_local_reward = 0.0
        self.episode_coop_reward = 0.0
        self.interaction_count = 0
        self.switch_count = 0

    def update_observation(self, observation: np.ndarray) -> None:
        """Validate against declared local state space and store a fresh copy."""
        obs_arr = np.asarray(observation, dtype=np.float32)
        if not self.local_state_space.contains(obs_arr):
            raise ValueError(
                f"{self.agent_id}: Observation shape/bounds mismatch for {self.local_state_space}."
            )
        self.observation = obs_arr.copy()

    def get_outgoing_message(self) -> np.ndarray:
        """
        Build a compact 4-feature summary message from current local observation:
        [queue_mean, wait_mean, vehicles_mean, current_phase].
        """
        n_edges = len(self.incoming_edges)
        queue_mean = float(np.mean(self.observation[:n_edges]))
        wait_mean = float(np.mean(self.observation[n_edges : 2 * n_edges]))
        vehicles_mean = float(np.mean(self.observation[2 * n_edges : 3 * n_edges]))
        current_phase = float(self.observation[-2])
        return np.array(
            [queue_mean, wait_mean, vehicles_mean, current_phase],
            dtype=np.float32,
        )

    def update_cooperative_observation(
        self, neighbor_messages: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Validate incoming messages from connected neighbors only and assemble
        the combined cooperative observation vector.
        """
        if set(neighbor_messages.keys()) != set(self.neighbors):
            raise ValueError(
                f"{self.agent_id}: Expected messages from {self.neighbors}, "
                f"received {sorted(neighbor_messages.keys())}."
            )

        self.received_messages = {
            nbr: np.asarray(neighbor_messages[nbr], dtype=np.float32).copy()
            for nbr in self.neighbors
        }
        msg_blocks = [self.received_messages[nbr] for nbr in self.neighbors]
        coop_vec = (
            np.concatenate([self.observation] + msg_blocks).astype(np.float32)
            if msg_blocks
            else self.observation.copy()
        )
        if not self.cooperative_state_space.contains(coop_vec):
            raise ValueError(
                f"{self.agent_id}: Cooperative observation violates {self.cooperative_state_space}."
            )
        self.cooperative_observation = coop_vec
        return self.cooperative_observation.copy()

    def record_action(self, action: int) -> None:
        """Validate against declared action space and record chosen action."""
        if not self.action_space.contains(action):
            raise ValueError(f"{self.agent_id}: Invalid action {action} for {self.action_space}.")
        act_int = int(action)
        if self.last_action is not None and act_int != self.last_action:
            self.switch_count += 1
        self.last_action = act_int

    def record_reward(self, coop_reward: float, local_reward: Optional[float] = None) -> None:
        """Record cooperative and local rewards for the current step."""
        if not np.isfinite(coop_reward):
            raise ValueError(f"{self.agent_id}: Cooperative reward must be finite.")
        self.latest_coop_reward = float(coop_reward)
        self.episode_coop_reward += self.latest_coop_reward

        if local_reward is not None:
            if not np.isfinite(local_reward):
                raise ValueError(f"{self.agent_id}: Local reward must be finite.")
            self.latest_local_reward = float(local_reward)
            self.episode_local_reward += self.latest_local_reward

        self.interaction_count += 1

    def _compute_local_pressures(self) -> tuple[float, float, int, float]:
        n_edges = len(self.incoming_edges)
        queues = self.observation[:n_edges]
        waits = self.observation[n_edges : 2 * n_edges]
        vehicles = self.observation[2 * n_edges : 3 * n_edges]
        pressure = queues + 0.5 * waits + 0.25 * vehicles

        group0 = float(np.sum(pressure[self._phase0_indices]))
        group1 = float(np.sum(pressure[self._phase1_indices]))
        current_phase = int(round(float(self.observation[-2])))
        green_elapsed = float(self.observation[-1])
        return group0, group1, current_phase, green_elapsed

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        mode: str = "adaptive_cooperative",
        policy_fn: Optional[Callable[[np.ndarray, Optional[np.ndarray]], int]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Select a valid action respecting `action_mask`.

        Modes:
        - "policy": External learned policy callable (DQN or PPO) receiving `observation` & `action_mask`.
        - "adaptive_cooperative": Local approach pressure coordinated with connected neighbor congestion.
        - "adaptive_local" / "adaptive": Local approach pressure only (no neighbor adjustment).
        - "random": Uniform random sampling among valid actions.
        - "hold": Keep current green phase.
        """
        if action_mask is not None:
            valid_actions = [i for i in range(self.num_actions) if int(action_mask[i]) == 1]
            if len(valid_actions) == 1:
                return int(valid_actions[0])

        if mode == "policy":
            if policy_fn is None:
                raise ValueError(f"{self.agent_id}: policy_fn is required when mode='policy'.")
            chosen = int(policy_fn(observation, action_mask))
        elif mode == "random":
            chosen = self.action_space.sample(mask=action_mask, rng=rng)
        elif mode == "hold":
            chosen = int(round(float(self.observation[-2])))
        elif mode in ("adaptive_local", "adaptive"):
            group0, group1, current_phase, green_elapsed = self._compute_local_pressures()
            opposing_pressure = group1 if current_phase == 0 else group0
            if green_elapsed >= 0.5 and opposing_pressure > 0.01:
                chosen = 1 - current_phase
            elif abs(group0 - group1) < 0.03:
                chosen = current_phase
            else:
                chosen = 0 if group0 >= group1 else 1
        elif mode == "adaptive_cooperative":
            n_edges = len(self.incoming_edges)
            queues = self.observation[:n_edges]
            waits = self.observation[n_edges : 2 * n_edges]
            vehicles = self.observation[2 * n_edges : 3 * n_edges]
            pressure = (queues + 0.5 * waits + 0.25 * vehicles).copy()

            # Adjust approach pressures using connected neighbor messages
            for idx, edge_id in enumerate(self.incoming_edges):
                upstream_node = self.incoming_edge_sources.get(edge_id)
                if upstream_node is None and len(edge_id) >= 2:
                    # Fallback for legacy 2-char junction-prefixed edge IDs when topology map is omitted
                    upstream_node = edge_id[:2]
                if upstream_node and upstream_node in self.received_messages:
                    nbr_queue = float(self.received_messages[upstream_node][0])
                    # Prioritize draining queues arriving from congested neighbors
                    pressure[idx] *= 1.0 + 0.5 * nbr_queue

            group0 = float(np.sum(pressure[self._phase0_indices]))
            group1 = float(np.sum(pressure[self._phase1_indices]))
            current_phase = int(round(float(self.observation[-2])))
            green_elapsed = float(self.observation[-1])

            opposing_pressure = group1 if current_phase == 0 else group0
            if green_elapsed >= 0.5 and opposing_pressure > 0.01:
                chosen = 1 - current_phase
            elif abs(group0 - group1) < 0.03:
                chosen = current_phase
            else:
                chosen = 0 if group0 >= group1 else 1
        else:
            raise ValueError(f"Unsupported action selection mode: {mode}")

        if action_mask is not None and int(action_mask[chosen]) == 0:
            chosen = int(np.argmax(action_mask))
        return chosen


class MultiAgentSystem:
    """
    Coordinates five cooperative `TrafficSignalAgent` instances with topology-derived
    neighbor communication and CTDE data routing over `MultiAgentSumoEnv`.
    """

    AGENT_ROLES: Dict[str, str] = {
        "A1": "West Arterial 3-Way Signal Controller (connected to B1)",
        "B0": "South Arterial 3-Way Signal Controller (connected to B1)",
        "B1": "Central 4-Way Hub Signal Controller (connected to A1, B0, B2, C1)",
        "B2": "North Arterial 3-Way Signal Controller (connected to B1)",
        "C1": "East Arterial 3-Way Signal Controller (connected to B1)",
    }

    def __init__(self, env: MultiAgentSumoEnv, seed: int = 42) -> None:
        self.env = env
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        specs = env.get_agent_specifications()
        self.neighbor_topology: Dict[str, List[str]] = env.get_neighbor_topology()
        self.agents: Dict[str, TrafficSignalAgent] = {}
        self.agent_junction_map: Dict[str, str] = {}
        self.tls_to_agent_id: Dict[str, str] = {}

        for tls_id in env.tls_ids:
            agent_id = f"Agent_{tls_id}"
            self.agent_junction_map[agent_id] = tls_id
            self.tls_to_agent_id[tls_id] = agent_id
            spec = specs[tls_id]
            self.agents[agent_id] = TrafficSignalAgent(
                agent_id=agent_id,
                tls_id=tls_id,
                role=self.AGENT_ROLES.get(tls_id, f"Signal Controller at {tls_id}"),
                neighbors=spec["neighbors"],
                incoming_edges=spec["incoming_edges"],
                outgoing_edges=spec["outgoing_edges"],
                phase_green_edges=spec["phase_green_edges"],
                state_space=spec["state_space"],
                action_space=spec["action_space"],
                reward_spec=spec["reward_spec"],
                incoming_edge_sources=spec.get("incoming_edge_sources"),
            )

        self.communication_topology: Dict[str, List[str]] = {
            agent_id: [self.tls_to_agent_id[nbr] for nbr in agent.neighbors]
            for agent_id, agent in self.agents.items()
        }
        self.latest_info: dict = {}
        self.latest_neighbor_messages: Dict[str, Dict[str, np.ndarray]] = {}

    def exchange_neighbor_messages(self) -> Dict[str, np.ndarray]:
        """
        Exchange compact 4-feature summary messages strictly along the verified
        SUMO neighbor topology and assemble cooperative observations per agent.
        """
        outgoing = {
            agent.tls_id: agent.get_outgoing_message()
            for agent in self.agents.values()
        }

        coop_obs: Dict[str, np.ndarray] = {}
        delivered: Dict[str, Dict[str, np.ndarray]] = {}
        for agent_id, agent in self.agents.items():
            nbr_msgs = {nbr: outgoing[nbr] for nbr in agent.neighbors}
            delivered[agent_id] = {nbr: msg.copy() for nbr, msg in nbr_msgs.items()}
            coop_obs[agent_id] = agent.update_cooperative_observation(nbr_msgs)

        self.latest_neighbor_messages = delivered
        return coop_obs

    def reset(self, seed: Optional[int] = None) -> tuple[Dict[str, np.ndarray], dict]:
        """Reset SUMO, update local observations, exchange neighbor messages, and return CTDE info."""
        use_seed = self.seed if seed is None else int(seed)
        local_obs, info = self.env.reset(seed=use_seed)
        self.latest_info = info

        agent_local_obs: Dict[str, np.ndarray] = {}
        for agent_id, agent in self.agents.items():
            agent.reset_episode_statistics()
            agent.update_observation(local_obs[agent.tls_id])
            agent_local_obs[agent_id] = agent.observation.copy()

        coop_obs = self.exchange_neighbor_messages()
        agent_masks = {
            agent_id: info["action_masks"][agent.tls_id].copy()
            for agent_id, agent in self.agents.items()
        }
        info = {
            **info,
            "local_observations": agent_local_obs,
            "cooperative_observations": coop_obs,
            "neighbor_messages": self.latest_neighbor_messages,
            "agent_action_masks": agent_masks,
        }
        self.latest_info = info
        return coop_obs, info

    def select_joint_actions(
        self,
        agent_observations: Dict[str, np.ndarray],
        mode: str = "adaptive_cooperative",
        policy_fns: Optional[Dict[str, Callable]] = None,
    ) -> Dict[str, int]:
        """Have all agents select valid actions simultaneously using cooperative observations."""
        masks = self.latest_info.get("action_masks", {})
        actions: Dict[str, int] = {}
        for agent_id, agent in self.agents.items():
            pfn = policy_fns.get(agent_id) if policy_fns else None
            mask = masks.get(agent.tls_id)
            actions[agent_id] = agent.select_action(
                observation=agent_observations[agent_id],
                action_mask=mask,
                mode=mode,
                policy_fn=pfn,
                rng=self.rng,
            )
        return actions

    def step(self, agent_actions: Dict[str, int]) -> dict:
        """Execute one synchronized joint step, exchange neighbor messages, and update rewards."""
        if set(agent_actions.keys()) != set(self.agents.keys()):
            raise ValueError(
                f"Expected actions for {list(self.agents.keys())}, got {list(agent_actions.keys())}"
            )

        joint_tls_actions = {
            agent.tls_id: int(agent_actions[agent_id])
            for agent_id, agent in self.agents.items()
        }
        next_obs, coop_rewards, terminated, truncated, info = self.env.step(joint_tls_actions)

        agent_local_obs: Dict[str, np.ndarray] = {}
        agent_rewards: Dict[str, dict] = {}
        for agent_id, agent in self.agents.items():
            executed = info["executed_actions"][agent.tls_id]
            agent.record_action(executed)
            agent.update_observation(next_obs[agent.tls_id])
            agent.record_reward(
                coop_reward=coop_rewards[agent.tls_id],
                local_reward=info["local_rewards"][agent.tls_id],
            )
            agent_local_obs[agent_id] = agent.observation.copy()
            agent_rewards[agent_id] = {
                "local_reward": agent.latest_local_reward,
                "coop_reward": agent.latest_coop_reward,
                "episode_local_reward": agent.episode_local_reward,
                "episode_coop_reward": agent.episode_coop_reward,
                "interaction_count": agent.interaction_count,
            }

        coop_obs = self.exchange_neighbor_messages()
        agent_masks = {
            agent_id: info["action_masks"][agent.tls_id].copy()
            for agent_id, agent in self.agents.items()
        }
        enriched_info = {
            **info,
            "local_observations": agent_local_obs,
            "cooperative_observations": coop_obs,
            "neighbor_messages": self.latest_neighbor_messages,
            "agent_action_masks": agent_masks,
        }
        self.latest_info = enriched_info

        return {
            "observations": agent_local_obs,
            "cooperative_observations": coop_obs,
            "global_observation": info["global_observation"],
            "neighbor_messages": self.latest_neighbor_messages,
            "action_masks": agent_masks,
            "actions": {aid: a.last_action for aid, a in self.agents.items()},
            "rewards": agent_rewards,
            "shared_reward": info["shared_reward"],
            "terminated": terminated,
            "truncated": truncated,
            "done": terminated or truncated,
            "info": enriched_info,
        }

    def get_ctde_packet(self) -> dict:
        """
        Return explicit Centralized Training with Decentralized Execution (CTDE) views:
        - `execution`: decentralized per-agent cooperative observations and action masks
        - `training`: centralized global observation, local/shared/cooperative rewards, and masks
        """
        coop_obs = {
            aid: agent.cooperative_observation.copy()
            for aid, agent in self.agents.items()
        }
        masks = {
            aid: self.latest_info["action_masks"][agent.tls_id].copy()
            for aid, agent in self.agents.items()
        }
        return {
            "execution": {
                "cooperative_observations": coop_obs,
                "action_masks": masks,
            },
            "training": {
                "global_observation": self.latest_info["global_observation"].copy(),
                "cooperative_observations": coop_obs,
                "action_masks": masks,
                "local_rewards": {
                    aid: agent.latest_local_reward for aid, agent in self.agents.items()
                },
                "shared_reward": self.latest_info.get("shared_reward", 0.0),
                "cooperative_rewards": {
                    aid: agent.latest_coop_reward for aid, agent in self.agents.items()
                },
            },
        }

    def get_specifications_dataframe(self) -> pd.DataFrame:
        """Return a summary table of each agent's role, topology, spaces, and reward design."""
        rows = []
        for agent_id, agent in self.agents.items():
            rows.append({
                "Agent_ID": agent_id,
                "Junction": agent.tls_id,
                "Role": agent.role,
                "Connected_Neighbors": ", ".join(self.communication_topology[agent_id]),
                "Local_State_Dim": agent.observation_dim,
                "Cooperative_State_Dim": agent.cooperative_dim,
                "Action_Space": f"Discrete({agent.num_actions}) {{0, 1}}",
                "Reward_Type": f"Cooperative (1-w)*local + w*shared (w={self.env.coop_weight})",
            })
        return pd.DataFrame(rows)

    def get_statistics_dataframe(self) -> pd.DataFrame:
        """Return per-agent episode statistics."""
        rows = []
        for agent_id, agent in self.agents.items():
            rows.append({
                "Agent": agent_id,
                "Junction": agent.tls_id,
                "Local_Dim": agent.observation_dim,
                "Coop_Dim": agent.cooperative_dim,
                "Last_Action": agent.last_action,
                "Latest_Local_Reward": round(agent.latest_local_reward, 4),
                "Latest_Coop_Reward": round(agent.latest_coop_reward, 4),
                "Episode_Local_Reward": round(agent.episode_local_reward, 4),
                "Episode_Coop_Reward": round(agent.episode_coop_reward, 4),
                "Switch_Count": agent.switch_count,
                "Interaction_Count": agent.interaction_count,
            })
        return pd.DataFrame(rows)

    # python tests/smoke_test.py; python main.py --mode demo --model dqn --seed 42; python main.py --mode demo --model mappo --seed 42; python main.py --mode xai --model dqn --seed 42; python main.py --mode xai --model mappo --seed 42
