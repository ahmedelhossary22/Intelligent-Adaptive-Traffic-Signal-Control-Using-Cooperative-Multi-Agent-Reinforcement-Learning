"""Fast end-to-end smoke test for environment, agents, RL checkpoints, and XAI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env import MultiAgentSumoEnv
from src.agents import MultiAgentSystem
from src.dqn import MultiAgentDQN
from src.mappo import MultiAgentPPO
from src.xai import make_scoring_fn, find_counterfactual_explanation


def run_smoke_test() -> None:
    env = MultiAgentSumoEnv(project_root=PROJECT_ROOT, use_gui=False)
    assert env.tls_ids == ["A1", "B0", "B1", "B2", "C1"]
    assert env.global_obs_dim == 61

    mas = MultiAgentSystem(env=env, seed=42)
    assert len(mas.agents) == 5

    dqn = MultiAgentDQN.load_checkpoint(
        PROJECT_ROOT / "models" / "dqn" / "cooperative_dqn_best.pt", device="cpu"
    )
    mappo = MultiAgentPPO.load_checkpoint(
        PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt", device="cpu"
    )

    try:
        coop_obs, info = mas.reset(seed=42)
        for aid, vec in coop_obs.items():
            assert np.all(np.isfinite(vec))
            assert mas.agents[aid].cooperative_state_space.contains(vec)

        dqn_actions = mas.select_joint_actions(coop_obs, mode="policy", policy_fns=dqn.get_policy_fns(epsilon=0.0))
        out = mas.step(dqn_actions)
        assert not out["done"]
        assert np.isfinite(out["shared_reward"])

        mappo_actions = mas.select_joint_actions(
            out["cooperative_observations"], mode="policy", policy_fns=mappo.get_policy_fns(deterministic=True)
        )
        assert set(mappo_actions.keys()) == set(mas.agents.keys())

        # Verify XAI scoring & counterfactual on Agent_B1
        score_dqn = make_scoring_fn(dqn, "dqn", "Agent_B1")(coop_obs["Agent_B1"])
        score_ppo = make_scoring_fn(mappo, "mappo", "Agent_B1")(coop_obs["Agent_B1"])
        assert np.isfinite(score_dqn).all() and np.isfinite(score_ppo).all()

        cf = find_counterfactual_explanation(
            dqn, "dqn", "Agent_B1", coop_obs["Agent_B1"], mas.agents["Agent_B1"].cooperative_feature_names, max_iters=60
        )
        assert "l2_distance" in cf
    finally:
        env.close()

    print("SMOKE TEST PASSED: env, 5-agent MAS, Double DQN, CTDE MAPPO, and XAI verified.")


if __name__ == "__main__":
    run_smoke_test()
