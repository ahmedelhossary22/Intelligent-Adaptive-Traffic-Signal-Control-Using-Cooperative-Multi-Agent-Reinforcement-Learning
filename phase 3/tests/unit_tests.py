"""
Offline unit tests for Phase 3 (runs without requiring Eclipse SUMO or PyTorch).

Verifies:
1. CLI argument parsing & model/mode validation in `main.py`
2. Robust `incoming_edge_sources` topology mapping & legacy fallback in `TrafficSignalAgent`
3. Consistency between `reports/implementation_report.md` and exported XAI/evaluation CSVs
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PHASE3_ROOT = Path(__file__).resolve().parent.parent
if str(PHASE3_ROOT) not in sys.path:
    sys.path.insert(0, str(PHASE3_ROOT))


def _install_mock_sumo_if_needed() -> None:
    """Provide minimal sumolib/traci stubs only when SUMO_HOME is unset for offline unit testing."""
    if os.environ.get("SUMO_HOME"):
        return
    os.environ["SUMO_HOME"] = str(PHASE3_ROOT)
    if "sumolib" not in sys.modules:
        sumolib_mod = types.ModuleType("sumolib")
        sumolib_mod.checkBinary = lambda name: name
        sumolib_mod.net = types.SimpleNamespace(readNet=lambda *a, **kw: None)
        sys.modules["sumolib"] = sumolib_mod
    if "traci" not in sys.modules:
        traci_mod = types.ModuleType("traci")
        traci_mod.isLoaded = lambda: False
        sys.modules["traci"] = traci_mod
    for pkg in ("torch", "torch.nn", "torch.optim", "torch.distributions", "shap"):
        if pkg not in sys.modules:
            try:
                __import__(pkg)
            except ImportError:
                mod = types.ModuleType(pkg)
                if pkg == "torch":
                    mod.nn = types.SimpleNamespace(Module=object)
                    mod.Tensor = object
                    mod.no_grad = lambda: (lambda f: f)
                if pkg == "torch.distributions":
                    mod.Categorical = object
                sys.modules[pkg] = mod


_install_mock_sumo_if_needed()

from src.env import BoxSpace, DiscreteSpace  # noqa: E402
from src.agents import TrafficSignalAgent  # noqa: E402
import main as phase3_main  # noqa: E402


class TestTrafficSignalAgentEdgeMapping(unittest.TestCase):
    def _make_agent(self, incoming_edges, incoming_edge_sources=None):
        n_edges = len(incoming_edges)
        fnames = (
            [f"queue_{e}" for e in incoming_edges]
            + [f"wait_{e}" for e in incoming_edges]
            + [f"vehicles_{e}" for e in incoming_edges]
            + ["current_phase", "green_elapsed_norm"]
        )
        return TrafficSignalAgent(
            agent_id="Agent_B1",
            tls_id="B1",
            role="Central Hub",
            neighbors=["A1", "B0"],
            incoming_edges=incoming_edges,
            outgoing_edges=["out_1"],
            phase_green_edges={0: [incoming_edges[0]], 1: [incoming_edges[1]]},
            state_space=BoxSpace(0.0, 1.0, (n_edges * 3 + 2,), feature_names=fnames),
            action_space=DiscreteSpace(2),
            reward_spec={},
            incoming_edge_sources=incoming_edge_sources,
        )

    def test_explicit_non_two_char_edge_sources(self):
        # Non-standard edge IDs where edge_id[:2] would NOT match "A1" or "B0"
        agent = self._make_agent(
            incoming_edges=["west_arterial_to_hub", "south_arterial_to_hub"],
            incoming_edge_sources={
                "west_arterial_to_hub": "A1",
                "south_arterial_to_hub": "B0",
            },
        )
        obs = np.array([0.2, 0.2, 0.1, 0.1, 0.2, 0.2, 0.0, 0.2], dtype=np.float32)
        agent.update_observation(obs)
        # Neighbor B0 is heavily congested (queue_mean=0.9), A1 is empty (0.0)
        agent.update_cooperative_observation(
            {
                "A1": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "B0": np.array([0.9, 0.5, 0.5, 1.0], dtype=np.float32),
            }
        )
        action = agent.select_action(
            agent.cooperative_observation,
            action_mask=np.array([1, 1], dtype=np.int8),
            mode="adaptive_cooperative",
        )
        # Phase 1 serves south_arterial_to_hub (from congested B0)
        self.assertEqual(action, 1)

    def test_legacy_prefix_fallback(self):
        agent = self._make_agent(incoming_edges=["A1B1", "B0B1"], incoming_edge_sources=None)
        obs = np.array([0.2, 0.2, 0.1, 0.1, 0.2, 0.2, 0.0, 0.2], dtype=np.float32)
        agent.update_observation(obs)
        agent.update_cooperative_observation(
            {
                "A1": np.array([0.9, 0.5, 0.5, 0.0], dtype=np.float32),
                "B0": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            }
        )
        action = agent.select_action(
            agent.cooperative_observation,
            action_mask=np.array([1, 1], dtype=np.int8),
            mode="adaptive_cooperative",
        )
        self.assertEqual(action, 0)


class TestReportArtifactConsistency(unittest.TestCase):
    def test_xai_csv_matches_implementation_report(self):
        report_text = (PHASE3_ROOT / "reports" / "implementation_report.md").read_text(encoding="utf-8")
        attr_df = pd.read_csv(PHASE3_ROOT / "results" / "xai" / "local_vs_neighbor_attribution.csv")
        sal_df = pd.read_csv(PHASE3_ROOT / "results" / "xai" / "saliency_vs_shap_correlation.csv")

        b1_dqn = attr_df[(attr_df["Agent"] == "Agent_B1") & (attr_df["Model"] == "DQN")]["Neighbor_Share_Pct"].iloc[0]
        b1_mappo = attr_df[(attr_df["Agent"] == "Agent_B1") & (attr_df["Model"] == "MAPPO")]["Neighbor_Share_Pct"].iloc[0]
        self.assertIn(f"{b1_dqn:.2f}%", report_text)
        self.assertIn(f"{b1_mappo:.2f}%", report_text)

        dqn_rho = sal_df[sal_df["Model"] == "Cooperative Double DQN"]["Spearman_Rho"]
        mappo_rho = sal_df[sal_df["Model"] == "CTDE MAPPO"]["Spearman_Rho"]
        self.assertIn(f"{dqn_rho.min():.3f}–{dqn_rho.max():.3f}", report_text)
        self.assertIn(f"{mappo_rho.min():.3f}–{mappo_rho.max():.3f}", report_text)


class TestPhase3CLI(unittest.TestCase):
    def test_parser_defaults_headless_and_supports_dqn_indep(self):
        parser = phase3_main.build_parser()
        args_eval = parser.parse_args(["--mode", "eval"])
        self.assertFalse(args_eval.gui)

        args_xai = parser.parse_args(["--mode", "xai", "--model", "dqn_indep"])
        self.assertFalse(args_xai.gui)
        self.assertEqual(args_xai.model, "dqn_indep")

        args_train = parser.parse_args(["--mode", "train", "--model", "mappo", "--rollout-episodes", "4", "--switch-penalty", "0.02"])
        self.assertEqual(args_train.rollout_episodes, 4)
        self.assertAlmostEqual(args_train.switch_penalty, 0.02)

    def test_unsupported_model_raises_value_error(self):
        with self.assertRaises(ValueError):
            phase3_main._load_model_system("unknown_model", seed=42)

    def test_missing_checkpoint_raises_file_not_found(self):
        orig_root = phase3_main.PROJECT_ROOT
        try:
            phase3_main.PROJECT_ROOT = Path("/nonexistent_phase3_root")
            for m in ("dqn", "dqn_indep", "mappo"):
                with self.assertRaises(FileNotFoundError):
                    phase3_main._load_model_system(m, seed=42)
        finally:
            phase3_main.PROJECT_ROOT = orig_root


if __name__ == "__main__":
    unittest.main(verbosity=2)
