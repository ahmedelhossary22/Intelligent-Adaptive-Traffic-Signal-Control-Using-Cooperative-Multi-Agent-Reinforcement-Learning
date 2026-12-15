"""
Multi-Agent SUMO Traffic Signal Control Environment.

Provides a clean, Gymnasium-style multi-agent interface over Eclipse SUMO / TraCI
for the 3x3 signalized grid network (5 controlled junctions: A1, B0, B1, B2, C1).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np


def _ensure_sumo_tools() -> str:
    """Ensure SUMO_HOME is set and SUMO tools are on sys.path."""
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise EnvironmentError(
            "SUMO_HOME environment variable is not set. "
            "Set SUMO_HOME to your Eclipse SUMO installation directory."
        )
    sumo_tools = os.path.join(sumo_home, "tools")
    if sumo_tools not in sys.path:
        sys.path.append(sumo_tools)
    return sumo_home


_ensure_sumo_tools()
import sumolib  # noqa: E402
import traci  # noqa: E402


class BoxSpace:
    """Continuous bounded vector space (Gymnasium Box-compatible interface)."""

    def __init__(
        self,
        low: float,
        high: float,
        shape: Tuple[int, ...],
        dtype: type = np.float32,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.low = np.full(shape, low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.feature_names = list(feature_names) if feature_names is not None else []

    def contains(self, x: np.ndarray) -> bool:
        arr = np.asarray(x)
        return (
            arr.shape == self.shape
            and bool(np.all(np.isfinite(arr)))
            and bool(np.all(arr >= self.low))
            and bool(np.all(arr <= self.high))
        )

    def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        gen = rng if rng is not None else np.random.default_rng()
        return gen.uniform(self.low, self.high).astype(self.dtype)

    def __repr__(self) -> str:
        return f"BoxSpace(low={float(self.low.min())}, high={float(self.high.max())}, shape={self.shape}, dtype={self.dtype})"


class DiscreteSpace:
    """Finite discrete action space (Gymnasium Discrete-compatible interface)."""

    def __init__(self, n: int, meanings: Optional[Dict[int, str]] = None) -> None:
        if n <= 0:
            raise ValueError("DiscreteSpace size n must be positive.")
        self.n = int(n)
        self.meanings = dict(meanings) if meanings is not None else {i: f"Action {i}" for i in range(n)}

    def contains(self, action: int) -> bool:
        return isinstance(action, (int, np.integer)) and 0 <= int(action) < self.n

    def sample(
        self,
        mask: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        gen = rng if rng is not None else np.random.default_rng()
        if mask is not None:
            valid = [i for i in range(self.n) if int(mask[i]) == 1]
            if not valid:
                raise ValueError("Action mask has no valid actions.")
            return int(gen.choice(valid))
        return int(gen.integers(0, self.n))

    def __repr__(self) -> str:
        return f"DiscreteSpace(n={self.n}, meanings={self.meanings})"


class MultiAgentSumoEnv:
    """
    Synchronized multi-agent RL environment for adaptive traffic signal control.

    Features:
    - Normalized local observations per junction (queue, waiting time, vehicle count,
      current green phase, normalized elapsed green time) plus human-readable feature names.
    - Global network observation vector (concatenated local states + global traffic metrics).
    - Coordinated joint-action execution over a fixed decision interval with automatic
      3-second yellow transitions and minimum green time enforcement + action masks.
    - Bounded local, shared (network-mean), and cooperative hybrid rewards.
    - Explicit Gymnasium-style episode management separating `terminated` vs `truncated`.
    """

    ACTION_SPACE: Dict[int, str] = {
        0: "First Green Phase",
        1: "Second Green Phase",
    }
    GREEN_PHASE_MAP: Dict[int, int] = {0: 0, 1: 2}
    YELLOW_PHASE_MAP: Dict[Tuple[int, int], int] = {(0, 1): 1, (1, 0): 3}

    EXPECTED_TLS_IDS: List[str] = ["A1", "B0", "B1", "B2", "C1"]

    MAX_QUEUE_NORM: float = 20.0
    MAX_WAIT_NORM: float = 200.0
    MAX_VEHICLES_NORM: float = 20.0
    MAX_GREEN_NORM: float = 60.0
    MAX_ACTIVE_VEHICLES_NORM: float = 60.0
    MAX_NETWORK_QUEUE_NORM: float = 50.0

    def __init__(
        self,
        project_root: Optional[Path | str] = None,
        use_gui: bool = False,
        gui_delay: int = 80,
        decision_interval: int = 5,
        yellow_duration: int = 3,
        min_green_duration: int = 5,
        max_steps: int = 200,
        queue_weight: float = 1.0,
        waiting_time_weight: float = 0.05,
        improvement_weight: float = 0.5,
        reward_scale: float = 20.0,
        coop_weight: float = 0.3,
        clip_reward: bool = True,
        reward_clip_range: Tuple[float, float] = (-1.0, 1.0),
        switch_penalty: float = 0.0,
        routes_file: Optional[Path | str] = None,
    ) -> None:
        if decision_interval <= 0:
            raise ValueError(f"decision_interval must be positive, got {decision_interval}.")
        if yellow_duration <= 0:
            raise ValueError(f"yellow_duration must be positive, got {yellow_duration}.")
        if decision_interval <= yellow_duration:
            raise ValueError(
                f"decision_interval ({decision_interval}s) must exceed "
                f"yellow_duration ({yellow_duration}s) so transitions complete within one step."
            )
        if min_green_duration < 0:
            raise ValueError(f"min_green_duration must be non-negative, got {min_green_duration}.")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}.")
        if gui_delay < 0:
            raise ValueError(f"gui_delay must be non-negative, got {gui_delay}.")
        if not 0.0 <= coop_weight <= 1.0:
            raise ValueError("coop_weight must be between 0 and 1.")
        if reward_scale <= 0:
            raise ValueError("reward_scale must be greater than 0.")
        if queue_weight < 0 or waiting_time_weight < 0 or improvement_weight < 0:
            raise ValueError("Reward weights must be non-negative.")
        if len(reward_clip_range) != 2 or reward_clip_range[0] >= reward_clip_range[1]:
            raise ValueError(f"Invalid reward_clip_range: {reward_clip_range}.")
        for norm_name in (
            "MAX_QUEUE_NORM",
            "MAX_WAIT_NORM",
            "MAX_VEHICLES_NORM",
            "MAX_GREEN_NORM",
            "MAX_ACTIVE_VEHICLES_NORM",
            "MAX_NETWORK_QUEUE_NORM",
        ):
            if getattr(self, norm_name) <= 0:
                raise ValueError(f"Normalization constant {norm_name} must be > 0.")

        self.sumo_home = _ensure_sumo_tools()
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)

        self.network_dir = self.project_root / "sumo_network"
        self.network_file = self.network_dir / "signalized_network.net.xml"
        self._custom_routes = routes_file is not None
        if routes_file is not None:
            rf = Path(routes_file)
            self.routes_file = rf if rf.is_absolute() else (self.network_dir / rf)
        else:
            self.routes_file = self.network_dir / "test_routes.rou.xml"
        self.sumo_config = self.network_dir / "fixed_time.sumocfg"
        self.switch_penalty = float(switch_penalty)

        for required in (self.network_file, self.routes_file, self.sumo_config):
            if not required.exists():
                raise FileNotFoundError(f"Required SUMO file not found: {required}")

        self.use_gui = use_gui
        self.gui_delay = int(gui_delay)
        self.sumo_binary = sumolib.checkBinary("sumo-gui" if use_gui else "sumo")

        self.decision_interval = int(decision_interval)
        self.yellow_duration = int(yellow_duration)
        self.min_green_duration = int(min_green_duration)
        self.max_steps = int(max_steps)

        self.queue_weight = float(queue_weight)
        self.waiting_time_weight = float(waiting_time_weight)
        self.improvement_weight = float(improvement_weight)
        self.reward_scale = float(reward_scale)
        self.coop_weight = float(coop_weight)
        self.clip_reward = bool(clip_reward)
        self.reward_clip_range = (float(reward_clip_range[0]), float(reward_clip_range[1]))

        self.green_hold_duration = 1_000_000.0

        # Parse network topology
        self.network = sumolib.net.readNet(str(self.network_file))
        self.tls_ids: List[str] = sorted(
            tls.getID() for tls in self.network.getTrafficLights()
        )
        if self.tls_ids != self.EXPECTED_TLS_IDS:
            raise ValueError(
                f"Expected traffic-light IDs {self.EXPECTED_TLS_IDS}, found {self.tls_ids}."
            )
        self.num_actions: int = len(self.ACTION_SPACE)

        self.junction_edge_map: Dict[str, Dict[str, List[str]]] = {}
        self.observation_dims: Dict[str, int] = {}
        self.feature_names: Dict[str, List[str]] = {}

        for tls_id in self.tls_ids:
            node = self.network.getNode(tls_id)
            incoming = sorted(e.getID() for e in node.getIncoming())
            outgoing = sorted(e.getID() for e in node.getOutgoing())
            self.junction_edge_map[tls_id] = {
                "incoming": incoming,
                "outgoing": outgoing,
            }
            # 3 traffic features per incoming edge + 2 signal-state features
            self.observation_dims[tls_id] = len(incoming) * 3 + 2
            self.feature_names[tls_id] = (
                [f"queue_{e}" for e in incoming]
                + [f"wait_{e}" for e in incoming]
                + [f"vehicles_{e}" for e in incoming]
                + ["current_phase", "green_elapsed_norm"]
            )

        self.global_obs_dim: int = sum(self.observation_dims.values()) + 3
        self.global_feature_names: List[str] = [
            f"{tls_id}:{fname}"
            for tls_id in self.tls_ids
            for fname in self.feature_names[tls_id]
        ] + ["net_active_vehicles_norm", "net_total_queue_norm", "sim_progress"]

        # Explicit per-agent and global state/action space declarations
        self.observation_spaces: Dict[str, BoxSpace] = {
            tls_id: BoxSpace(
                low=0.0,
                high=1.0,
                shape=(self.observation_dims[tls_id],),
                dtype=np.float32,
                feature_names=self.feature_names[tls_id],
            )
            for tls_id in self.tls_ids
        }
        self.global_observation_space: BoxSpace = BoxSpace(
            low=0.0,
            high=1.0,
            shape=(self.global_obs_dim,),
            dtype=np.float32,
            feature_names=self.global_feature_names,
        )
        self.action_spaces: Dict[str, DiscreteSpace] = {
            tls_id: DiscreteSpace(n=self.num_actions, meanings=self.ACTION_SPACE)
            for tls_id in self.tls_ids
        }
        self.reward_spec: Dict[str, object] = {
            "cost_formula": "C_i(t) = w_q * Q_i(t) + w_w * W_i(t)",
            "local_reward_formula": (
                "r_local_i(t) = clip((-C_i(t) + lambda * (C_i(t-1) - C_i(t))) / reward_scale, -1.0, 1.0)"
                if self.clip_reward
                else "r_local_i(t) = (-C_i(t) + lambda * (C_i(t-1) - C_i(t))) / reward_scale"
            ),
            "shared_reward_formula": "r_shared(t) = mean_j(r_local_j(t))",
            "cooperative_reward_formula": "r_i(t) = (1 - coop_weight) * r_local_i(t) + coop_weight * r_shared(t)",
            "local_reward_bounds": list(self.reward_clip_range) if self.clip_reward else None,
            "parameters": {
                "queue_weight": self.queue_weight,
                "waiting_time_weight": self.waiting_time_weight,
                "improvement_weight": self.improvement_weight,
                "reward_scale": self.reward_scale,
                "coop_weight": self.coop_weight,
                "clip_reward": self.clip_reward,
                "reward_clip_range": list(self.reward_clip_range),
            },
        }

        # Parse and validate traffic-light phase definitions and network neighbor topology
        self.tls_phase_data = self._parse_tls_phases()
        self.phase_validation_report: Dict[str, dict] = self._validate_tls_phases()
        self.phase_green_edges: Dict[str, Dict[int, List[str]]] = self._compute_phase_green_edges()
        self.neighbor_topology: Dict[str, List[str]] = self._compute_neighbor_topology()

        # Episode state
        self.step_count: int = 0
        self.sim_seconds: int = 0
        self.terminated: bool = False
        self.truncated: bool = False
        self.current_actions: Dict[str, int] = {}
        self.time_in_green: Dict[str, float] = {}
        self.previous_costs: Dict[str, float] = {}
        self.total_departed: int = 0
        self.total_arrived: int = 0

    def _parse_tls_phases(self) -> Dict[str, List[dict]]:
        tree = ET.parse(self.network_file)
        root = tree.getroot()
        phases_by_tls: Dict[str, List[dict]] = {}
        for tl in root.findall("tlLogic"):
            tls_id = tl.get("id")
            phases_by_tls[tls_id] = [
                {
                    "phase_index": idx,
                    "duration": float(ph.get("duration")),
                    "state": ph.get("state"),
                }
                for idx, ph in enumerate(tl.findall("phase"))
            ]
        return phases_by_tls

    def _validate_tls_phases(self) -> Dict[str, dict]:
        """Validate phase count, link lengths, green movements, and yellow transition safety."""
        tls_objects = {tls.getID(): tls for tls in self.network.getTrafficLights()}
        report: Dict[str, dict] = {}

        for tls_id in self.tls_ids:
            phases = self.tls_phase_data.get(tls_id, [])
            if len(phases) != 4:
                raise ValueError(f"Junction {tls_id}: expected 4 phases, found {len(phases)}.")

            states = [p["state"] for p in phases]
            durations = [p["duration"] for p in phases]
            if any(d <= 0 for d in durations):
                raise ValueError(f"Junction {tls_id}: all phase durations must be > 0, got {durations}.")

            expected_links = len(tls_objects[tls_id].getLinks())
            if expected_links <= 0 or any(len(s) != expected_links for s in states):
                raise ValueError(
                    f"Junction {tls_id}: phase state lengths {[len(s) for s in states]} "
                    f"do not match controlled links ({expected_links})."
                )

            p0, p1, p2, p3 = states
            if p0 == p2:
                raise ValueError(f"Junction {tls_id}: Phase 0 and Phase 2 states must differ.")
            for idx, gp in ((0, p0), (2, p2)):
                if not any(c in ("G", "g") for c in gp) or "r" not in gp:
                    raise ValueError(
                        f"Junction {tls_id}: Phase {idx} ({gp}) must have both green and red links."
                    )

            yellow_0_to_1 = 0
            yellow_1_to_0 = 0
            for k in range(expected_links):
                # No green link may drop directly to red without yellow in the transition phase
                if p0[k] in ("G", "g") and p2[k] == "r":
                    if p1[k] not in ("y", "Y"):
                        raise ValueError(
                            f"Junction {tls_id} link {k}: green-to-red (Phase 0->2) lacks yellow in Phase 1 ({p1})."
                        )
                    yellow_0_to_1 += 1
                if p2[k] in ("G", "g") and p0[k] == "r":
                    if p3[k] not in ("y", "Y"):
                        raise ValueError(
                            f"Junction {tls_id} link {k}: green-to-red (Phase 2->0) lacks yellow in Phase 3 ({p3})."
                        )
                    yellow_1_to_0 += 1

            if yellow_0_to_1 == 0 or yellow_1_to_0 == 0:
                raise ValueError(
                    f"Junction {tls_id}: expected non-zero yellow transition links for both directions."
                )

            report[tls_id] = {
                "num_links": expected_links,
                "phase_0_state": p0,
                "phase_1_state": p1,
                "phase_2_state": p2,
                "phase_3_state": p3,
                "yellow_0_to_1_links": yellow_0_to_1,
                "yellow_1_to_0_links": yellow_1_to_0,
                "valid": True,
            }
        return report

    def _compute_neighbor_topology(self) -> Dict[str, List[str]]:
        """Derive direct controlled-junction neighbor graph from the SUMO network."""
        tls_set = set(self.tls_ids)
        topology: Dict[str, List[str]] = {}
        for tls_id in self.tls_ids:
            node = self.network.getNode(tls_id)
            connected = set()
            for edge in node.getIncoming():
                connected.add(edge.getFromNode().getID())
            for edge in node.getOutgoing():
                connected.add(edge.getToNode().getID())
            topology[tls_id] = sorted((connected & tls_set) - {tls_id})
        return topology

    def get_neighbor_topology(self) -> Dict[str, List[str]]:
        """Return a copy of the SUMO-derived controlled-junction neighbor topology."""
        return {tls_id: list(nbrs) for tls_id, nbrs in self.neighbor_topology.items()}

    def _compute_phase_green_edges(self) -> Dict[str, Dict[int, List[str]]]:
        """Map each RL action {0, 1} to the incoming edges given green in that phase."""
        mapping: Dict[str, Dict[int, List[str]]] = {}
        for tls in self.network.getTrafficLights():
            tls_id = tls.getID()
            links = tls.getLinks()
            phases = self.tls_phase_data[tls_id]
            action_edges: Dict[int, List[str]] = {}
            for action, phase_idx in self.GREEN_PHASE_MAP.items():
                state_str = phases[phase_idx]["state"]
                green_set = set()
                for link_idx, conns in links.items():
                    if link_idx < len(state_str) and state_str[link_idx] in ("G", "g"):
                        for from_lane, _, _ in conns:
                            green_set.add(from_lane.getEdge().getID())
                action_edges[action] = sorted(green_set)
            mapping[tls_id] = action_edges
        return mapping

    # ------------------------------------------------------------------
    # Observations (Local & Global)
    # ------------------------------------------------------------------
    def get_junction_observation(self, tls_id: str) -> np.ndarray:
        """Return normalized local observation vector for one controlled junction."""
        if tls_id not in self.junction_edge_map:
            raise ValueError(f"Unknown traffic-light ID: {tls_id}")

        incoming_edges = self.junction_edge_map[tls_id]["incoming"]
        queues, waits, vehicles = [], [], []

        for edge_id in incoming_edges:
            q = traci.edge.getLastStepHaltingNumber(edge_id)
            w = traci.edge.getWaitingTime(edge_id)
            v = traci.edge.getLastStepVehicleNumber(edge_id)

            queues.append(min(float(q) / self.MAX_QUEUE_NORM, 1.0))
            waits.append(min(float(w) / self.MAX_WAIT_NORM, 1.0))
            vehicles.append(min(float(v) / self.MAX_VEHICLES_NORM, 1.0))

        phase_feat = float(self.current_actions.get(tls_id, 0))
        green_feat = min(float(self.time_in_green.get(tls_id, 0)) / self.MAX_GREEN_NORM, 1.0)

        return np.array(
            queues + waits + vehicles + [phase_feat, green_feat],
            dtype=np.float32,
        )

    def get_local_observations(self) -> Dict[str, np.ndarray]:
        """Return local observation vectors for all controlled junctions."""
        return {tls_id: self.get_junction_observation(tls_id) for tls_id in self.tls_ids}

    def get_global_observation(
        self, local_obs: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """Return concatenated global state vector + network-wide normalized indicators."""
        if local_obs is None:
            local_obs = self.get_local_observations()

        concat_local = np.concatenate([local_obs[tls_id] for tls_id in self.tls_ids])

        active_vehicles = traci.vehicle.getIDCount()
        total_queue = sum(
            traci.edge.getLastStepHaltingNumber(edge_id)
            for tls_id in self.tls_ids
            for edge_id in self.junction_edge_map[tls_id]["incoming"]
        )
        progress = min(float(self.step_count) / max(self.max_steps, 1), 1.0)

        global_extras = np.array(
            [
                min(float(active_vehicles) / self.MAX_ACTIVE_VEHICLES_NORM, 1.0),
                min(float(total_queue) / self.MAX_NETWORK_QUEUE_NORM, 1.0),
                progress,
            ],
            dtype=np.float32,
        )
        return np.concatenate([concat_local, global_extras]).astype(np.float32)

    def get_global_metrics(self) -> Dict[str, float]:
        """Return raw (unnormalized) network traffic metrics for logging/evaluation."""
        active_ids = traci.vehicle.getIDList()
        speeds = [traci.vehicle.getSpeed(vid) for vid in active_ids]
        total_queue = sum(
            traci.edge.getLastStepHaltingNumber(edge_id)
            for tls_id in self.tls_ids
            for edge_id in self.junction_edge_map[tls_id]["incoming"]
        )
        total_wait = sum(
            traci.edge.getWaitingTime(edge_id)
            for tls_id in self.tls_ids
            for edge_id in self.junction_edge_map[tls_id]["incoming"]
        )
        return {
            "simulation_time": float(traci.simulation.getTime()),
            "active_vehicles": float(len(active_ids)),
            "total_queue": float(total_queue),
            "total_waiting_time": float(total_wait),
            "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
            "total_departed": float(self.total_departed),
            "total_arrived": float(self.total_arrived),
            "remaining_vehicles": float(traci.simulation.getMinExpectedNumber()),
        }

    # ------------------------------------------------------------------
    # Action Masks & Signal Control
    # ------------------------------------------------------------------
    def get_action_masks(self) -> Dict[str, np.ndarray]:
        """
        Return valid-action binary masks (shape (2,)) for each junction.

        While time_in_green < min_green_duration, only keeping the current green
        phase is valid. Once min_green_duration is met, both actions {0, 1} are valid.
        """
        masks: Dict[str, np.ndarray] = {}
        for tls_id in self.tls_ids:
            if self.time_in_green[tls_id] >= self.min_green_duration:
                masks[tls_id] = np.array([1, 1], dtype=np.int8)
            else:
                mask = np.zeros(self.num_actions, dtype=np.int8)
                mask[self.current_actions[tls_id]] = 1
                masks[tls_id] = mask
        return masks

    # ------------------------------------------------------------------
    # Reward Calculation (Local, Shared, Cooperative)
    # ------------------------------------------------------------------
    def calculate_junction_cost(self, tls_id: str) -> float:
        """Compute raw congestion cost for one controlled junction."""
        incoming_edges = self.junction_edge_map[tls_id]["incoming"]
        total_queue = sum(traci.edge.getLastStepHaltingNumber(e) for e in incoming_edges)
        total_wait = sum(traci.edge.getWaitingTime(e) for e in incoming_edges)
        return float(self.queue_weight * total_queue + self.waiting_time_weight * total_wait)

    def calculate_rewards(self) -> Tuple[Dict[str, float], Dict[str, float], float, Dict[str, float]]:
        """
        Compute local rewards, shared network reward, and cooperative rewards.

        Returns:
            cooperative_rewards: Per-agent reward blending local & shared signal.
            local_rewards: Purely local per-junction reward.
            shared_reward: Mean reward across all controlled junctions.
            current_costs: Current congestion cost per junction.
        """
        local_rewards: Dict[str, float] = {}
        current_costs: Dict[str, float] = {}

        for tls_id in self.tls_ids:
            curr = self.calculate_junction_cost(tls_id)
            prev = self.previous_costs[tls_id]
            improvement = prev - curr
            raw_reward = -curr + self.improvement_weight * improvement
            if self.switch_penalty > 0.0 and tls_id in getattr(self, "_last_switched_tls", ()):
                raw_reward -= self.switch_penalty * self.reward_scale
            scaled_reward = raw_reward / self.reward_scale
            if self.clip_reward:
                local_rewards[tls_id] = float(
                    np.clip(scaled_reward, self.reward_clip_range[0], self.reward_clip_range[1])
                )
            else:
                local_rewards[tls_id] = float(scaled_reward)
            current_costs[tls_id] = curr
            self.previous_costs[tls_id] = curr

        shared_reward = float(np.mean(list(local_rewards.values())))
        cooperative_rewards = {
            tls_id: float(
                (1.0 - self.coop_weight) * local_rewards[tls_id]
                + self.coop_weight * shared_reward
            )
            for tls_id in self.tls_ids
        }
        return cooperative_rewards, local_rewards, shared_reward, current_costs

    # ------------------------------------------------------------------
    # Episode Lifecycle (Reset, Coordinated Step, Close)
    # ------------------------------------------------------------------
    def reset(
        self, seed: Optional[int] = None, use_gui: Optional[bool] = None
    ) -> Tuple[Dict[str, np.ndarray], dict]:
        """Start a fresh SUMO episode and return (local_observations, info)."""
        self.close()

        if use_gui is not None:
            self.use_gui = use_gui
            self.sumo_binary = sumolib.checkBinary("sumo-gui" if use_gui else "sumo")

        sumo_cmd = [
            self.sumo_binary,
            "-c",
            str(self.sumo_config),
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
        ]
        if self._custom_routes:
            sumo_cmd.extend(["-r", str(self.routes_file)])
        if self.use_gui:
            sumo_cmd.extend(["--start", "--delay", str(self.gui_delay)])
        if seed is not None:
            sumo_cmd.extend(["--seed", str(int(seed))])

        traci.start(sumo_cmd)

        self.step_count = 0
        self.sim_seconds = 0
        self.terminated = False
        self.truncated = False
        self.total_departed = 0
        self.total_arrived = 0

        self.current_actions = {tls_id: 0 for tls_id in self.tls_ids}
        self.time_in_green = {tls_id: 0.0 for tls_id in self.tls_ids}

        for tls_id in self.tls_ids:
            traci.trafficlight.setPhase(tls_id, self.GREEN_PHASE_MAP[0])
            traci.trafficlight.setPhaseDuration(tls_id, self.green_hold_duration)

        # Advance 1 initial simulation second so initial vehicles enter the network
        initial_sim_time = float(traci.simulation.getTime())
        traci.simulationStep()
        current_sim_time = float(traci.simulation.getTime())
        initial_green_elapsed = current_sim_time - initial_sim_time

        for tls_id in self.tls_ids:
            self.time_in_green[tls_id] = initial_green_elapsed

        self.sim_seconds += 1
        self.total_departed += traci.simulation.getDepartedNumber()
        self.total_arrived += traci.simulation.getArrivedNumber()

        self.previous_costs = {
            tls_id: self.calculate_junction_cost(tls_id) for tls_id in self.tls_ids
        }
        self._last_switched_tls: set[str] = set()

        local_obs = self.get_local_observations()
        info = {
            "step_count": self.step_count,
            "simulation_time": float(traci.simulation.getTime()),
            "global_observation": self.get_global_observation(local_obs),
            "action_masks": self.get_action_masks(),
            "current_actions": self.current_actions.copy(),
            "time_in_green": self.time_in_green.copy(),
            "global_metrics": self.get_global_metrics(),
            "termination_reason": None,
        }
        return local_obs, info

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, bool, dict]:
        """
        Execute one coordinated multi-agent decision step of `decision_interval` seconds.

        Returns:
            observations: Dict[tls_id, np.ndarray]
            rewards: Dict[tls_id, float] (cooperative reward per agent)
            terminated: bool (True if all vehicles finished their routes)
            truncated: bool (True if max_steps reached before natural termination)
            info: dict with local_rewards, shared_reward, global_observation,
                  action_masks, executed_actions, global_metrics, termination_reason
        """
        if not traci.isLoaded():
            raise RuntimeError("SUMO simulation is not running. Call reset() first.")
        if self.terminated or self.truncated:
            raise RuntimeError("Episode has ended. Call reset() before stepping again.")
        if not isinstance(actions, dict) or set(actions.keys()) != set(self.tls_ids):
            raise ValueError(f"actions must be a dict with exact keys {self.tls_ids}")

        masks = self.get_action_masks()
        executed_actions: Dict[str, int] = {}
        switching_tls: List[str] = []

        for tls_id in self.tls_ids:
            req_action = int(actions[tls_id])
            if req_action not in self.ACTION_SPACE:
                raise ValueError(f"Invalid action {req_action} for junction {tls_id}.")

            # Enforce minimum green constraint via action mask
            if masks[tls_id][req_action] == 0:
                req_action = self.current_actions[tls_id]

            executed_actions[tls_id] = req_action

            if req_action != self.current_actions[tls_id]:
                yellow_phase = self.YELLOW_PHASE_MAP[(self.current_actions[tls_id], req_action)]
                traci.trafficlight.setPhase(tls_id, yellow_phase)
                traci.trafficlight.setPhaseDuration(tls_id, float(self.yellow_duration))
                switching_tls.append(tls_id)

        # Advance shared SUMO simulation across `decision_interval` seconds
        yellow_seconds_observed: Dict[str, int] = {tls_id: 0 for tls_id in switching_tls}
        expected_yellow_phases: Dict[str, int] = {
            tls_id: self.YELLOW_PHASE_MAP[(self.current_actions[tls_id], executed_actions[tls_id])]
            for tls_id in switching_tls
        }

        for sub_sec in range(1, self.decision_interval + 1):
            if sub_sec <= self.yellow_duration:
                for tls_id in switching_tls:
                    if traci.trafficlight.getPhase(tls_id) == expected_yellow_phases[tls_id]:
                        yellow_seconds_observed[tls_id] += 1

            traci.simulationStep()
            self.sim_seconds += 1
            self.total_departed += traci.simulation.getDepartedNumber()
            self.total_arrived += traci.simulation.getArrivedNumber()

            # Complete yellow -> green transitions at exact yellow_duration boundary
            if sub_sec == self.yellow_duration:
                for tls_id in switching_tls:
                    target_action = executed_actions[tls_id]
                    traci.trafficlight.setPhase(tls_id, self.GREEN_PHASE_MAP[target_action])
                    traci.trafficlight.setPhaseDuration(tls_id, self.green_hold_duration)
                    self.current_actions[tls_id] = target_action
                    self.time_in_green[tls_id] = 0.0

            # Track elapsed green time after yellow completes (or continuously if not switching)
            for tls_id in self.tls_ids:
                if tls_id in switching_tls:
                    if sub_sec > self.yellow_duration:
                        self.time_in_green[tls_id] += 1.0
                else:
                    self.time_in_green[tls_id] += 1.0

            # Stop early if all vehicles have completed their journeys
            if traci.simulation.getMinExpectedNumber() <= 0:
                # Ensure any mid-yellow transition isn't left dangling in state tracking
                for tls_id in switching_tls:
                    if self.current_actions[tls_id] != executed_actions[tls_id]:
                        self.current_actions[tls_id] = executed_actions[tls_id]
                        self.time_in_green[tls_id] = 0.0
                break

        self.step_count += 1

        local_obs = self.get_local_observations()
        global_obs = self.get_global_observation(local_obs)
        self._last_switched_tls = set(switching_tls)
        coop_rewards, local_rewards, shared_reward, current_costs = self.calculate_rewards()

        remaining = traci.simulation.getMinExpectedNumber()
        termination_reason: Optional[str] = None
        if remaining <= 0:
            self.terminated = True
            termination_reason = "All vehicles completed their trips."
        elif self.step_count >= self.max_steps:
            self.truncated = True
            termination_reason = "Maximum decision steps reached."

        info = {
            "step_count": self.step_count,
            "simulation_time": float(traci.simulation.getTime()),
            "remaining_vehicles": int(remaining),
            "executed_actions": executed_actions,
            "switching_junctions": switching_tls,
            "yellow_seconds_observed": yellow_seconds_observed,
            "current_actions": self.current_actions.copy(),
            "time_in_green": self.time_in_green.copy(),
            "action_masks": self.get_action_masks(),
            "local_rewards": local_rewards,
            "shared_reward": shared_reward,
            "junction_costs": current_costs,
            "global_observation": global_obs,
            "global_metrics": self.get_global_metrics(),
            "termination_reason": termination_reason,
        }
        return local_obs, coop_rewards, self.terminated, self.truncated, info

    def get_agent_specifications(self) -> Dict[str, dict]:
        """Return formal state space, action space, and reward spec per junction."""
        return {
            tls_id: {
                "junction_id": tls_id,
                "incoming_edges": self.junction_edge_map[tls_id]["incoming"],
                "outgoing_edges": self.junction_edge_map[tls_id]["outgoing"],
                "incoming_edge_sources": {
                    edge_id: self.network.getEdge(edge_id).getFromNode().getID()
                    for edge_id in self.junction_edge_map[tls_id]["incoming"]
                },
                "neighbors": self.neighbor_topology[tls_id],
                "phase_green_edges": self.phase_green_edges[tls_id],
                "state_space": self.observation_spaces[tls_id],
                "state_dim": self.observation_dims[tls_id],
                "feature_names": self.feature_names[tls_id],
                "action_space": self.action_spaces[tls_id],
                "num_actions": self.num_actions,
                "reward_spec": self.reward_spec,
            }
            for tls_id in self.tls_ids
        }

    def close(self) -> None:
        """Close TraCI connection if active."""
        if traci.isLoaded():
            traci.close()
