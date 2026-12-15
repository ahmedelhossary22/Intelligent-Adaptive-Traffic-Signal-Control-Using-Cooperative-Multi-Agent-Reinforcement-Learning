"""
Command-Line Entry Point for Cooperative MARL & XAI Traffic Signal Control (Phase 3).

Examples:
    python main.py --mode demo --model dqn --seed 42
    python main.py --mode demo --model dqn_indep --seed 42
    python main.py --mode demo --model mappo --gui --delay 80
    python main.py --mode eval --seeds 42 101 102
    python main.py --mode xai --model dqn --seed 42
    python main.py --mode train --model mappo --episodes 100 --val-seed 999 --switch-penalty 0.02
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env import MultiAgentSumoEnv
from src.agents import MultiAgentSystem
from src.dqn import MultiAgentDQN
from src.mappo import MultiAgentPPO
from src.xai import (
    collect_policy_trajectories,
    fit_surrogate_rule_trees,
    match_tree_decision_path,
    find_counterfactual_explanation,
)


SUPPORTED_MODELS = ("dqn", "dqn_indep", "mappo")


def _mask_neighbors_if_needed(
    obs_dict: Dict[str, np.ndarray], mas: MultiAgentSystem, mask_neighbors: bool
) -> Dict[str, np.ndarray]:
    if not mask_neighbors:
        return obs_dict
    out: Dict[str, np.ndarray] = {}
    for aid, vec in obs_dict.items():
        v = vec.copy()
        v[mas.agents[aid].observation_dim :] = 0.0
        out[aid] = v
    return out


def _load_model_system(
    model_name: str, seed: int
) -> Tuple[object, Dict[str, Callable], str, bool, str]:
    """
    Load checkpoint and return (model_sys, policy_fns, label, mask_neighbors, xai_model_type).
    Raises ValueError for unsupported model names and FileNotFoundError if checkpoint is missing.
    """
    if model_name == "dqn":
        ckpt = PROJECT_ROOT / "models" / "dqn" / "cooperative_dqn_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for 'dqn': {ckpt}. Run '--mode train --model dqn' first."
            )
        policy_sys = MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        return policy_sys, policy_sys.get_policy_fns(epsilon=0.0), "Cooperative Double DQN", False, "dqn"

    if model_name == "dqn_indep":
        ckpt = PROJECT_ROOT / "models" / "dqn_independent" / "independent_dqn_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for 'dqn_indep': {ckpt}. Run '--mode train --model dqn_indep' first."
            )
        policy_sys = MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        return policy_sys, policy_sys.get_policy_fns(epsilon=0.0), "Independent Double DQN (No-Neighbors)", True, "dqn"

    if model_name == "mappo":
        ckpt = PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for 'mappo': {ckpt}. Run '--mode train --model mappo' first."
            )
        policy_sys = MultiAgentPPO.load_checkpoint(ckpt, device="cpu", seed=seed)
        return policy_sys, policy_sys.get_policy_fns(deterministic=True), "CTDE MAPPO", False, "mappo"

    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {', '.join(SUPPORTED_MODELS)}.")


def run_demo(
    model_name: str,
    seed: int,
    use_gui: bool,
    delay_ms: int,
    routes_file: Optional[str],
) -> None:
    _, policy_fns, label, mask_neighbors, _ = _load_model_system(model_name, seed=seed)
    env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT,
        use_gui=use_gui,
        gui_delay=delay_ms,
        routes_file=routes_file,
    )
    mas = MultiAgentSystem(env=env, seed=seed)

    queues = []
    try:
        coop_obs, info = mas.reset(seed=seed)
        coop_obs = _mask_neighbors_if_needed(coop_obs, mas, mask_neighbors)
        while True:
            actions = mas.select_joint_actions(coop_obs, mode="policy", policy_fns=policy_fns)
            out = mas.step(actions)
            coop_obs = _mask_neighbors_if_needed(out["cooperative_observations"], mas, mask_neighbors)
            info = out["info"]
            queues.append(info["global_metrics"]["total_queue"])
            if out["done"]:
                break
    finally:
        stats_df = mas.get_statistics_dataframe()
        env.close()

    gm = info["global_metrics"]
    print("=" * 65)
    print(f"RUN SUMMARY — {label} (seed={seed}, gui={use_gui})")
    print("=" * 65)
    print(f"Steps            : {info['step_count']} ({info['simulation_time']:.1f}s)")
    print(f"Arrived Vehicles : {int(gm['total_arrived'])} (terminated={out['terminated']})")
    print(f"Mean Queue       : {np.mean(queues):.2f} vehicles (max={np.max(queues):.1f})")
    print(f"Total Coop Reward: {stats_df['Episode_Coop_Reward'].sum():.3f}")
    print(f"Total Switches   : {int(stats_df['Switch_Count'].sum())}")


def run_eval(
    seeds: list[int],
    routes_file: Optional[str],
    use_gui: bool = False,
    delay_ms: int = 0,
    model_name: Optional[str] = None,
) -> None:
    models_to_eval = SUPPORTED_MODELS if model_name in (None, "all") else (model_name,)
    for m in models_to_eval:
        for s in seeds:
            run_demo(m, seed=s, use_gui=use_gui, delay_ms=delay_ms, routes_file=routes_file)


def run_xai(
    model_name: str,
    seed: int,
    use_gui: bool = False,
    delay_ms: int = 0,
    routes_file: Optional[str] = None,
) -> None:
    model_sys, _, label, mask_neighbors, xai_model_type = _load_model_system(model_name, seed=seed)
    env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT,
        use_gui=use_gui,
        gui_delay=delay_ms,
        routes_file=routes_file,
    )
    mas = MultiAgentSystem(env=env, seed=seed)
    try:
        traj = collect_policy_trajectories(mas, model_sys, xai_model_type, seeds=[seed])
        if mask_neighbors:
            for aid, rec in traj.items():
                rec["X"][:, mas.agents[aid].observation_dim :] = 0.0
        trees = fit_surrogate_rule_trees(traj, max_depth=3)
        hub = "Agent_B1"
        peak_i = int(np.argmax(traj[hub]["meta"]["total_queue"].to_numpy()))
        x_peak = traj[hub]["X"][peak_i]
        fnames = traj[hub]["feature_names"]
        rule = match_tree_decision_path(trees["models"][hub], x_peak, fnames)
        cf = find_counterfactual_explanation(model_sys, xai_model_type, hub, x_peak, fnames)
        print(f"XAI Snapshot ({label} @ {hub}, seed={seed}, gui={use_gui}):")
        print("  Surrogate Rule:", rule["rule_string"])
        print(
            f"  Counterfactual: Action {cf['original_action']} -> {cf['target_action']} "
            f"(flipped={cf['flipped']}, L2={cf['l2_distance']:.3f})"
        )
    finally:
        env.close()


def run_train(
    model_name: str,
    episodes: int,
    val_seed: int,
    switch_penalty: float,
    routes_file: Optional[str],
    rollout_episodes: int = 4,
) -> None:
    """Train Cooperative Double DQN, Independent (No-Neighbor) DQN, or CTDE MAPPO."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}' for training. Choose from: {', '.join(SUPPORTED_MODELS)}.")

    train_env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT, use_gui=False, switch_penalty=switch_penalty, routes_file=routes_file
    )
    eval_env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT, use_gui=False, switch_penalty=0.0, routes_file=routes_file
    )
    mas = MultiAgentSystem(env=train_env, seed=42)
    eval_mas = MultiAgentSystem(env=eval_env, seed=42)
    mask_neighbors = model_name == "dqn_indep"

    best_val = -float("inf")
    if model_name in ("dqn", "dqn_indep"):
        agent_sys = MultiAgentDQN(
            mas=mas,
            hidden_dim=128,
            lr=1e-3,
            gamma=0.99,
            tau=0.01,
            batch_size=64,
            buffer_capacity=25000,
            device="cpu",
            seed=42,
        )
        ckpt_dir = PROJECT_ROOT / "models" / ("dqn_independent" if model_name == "dqn_indep" else "dqn")
        best_path = ckpt_dir / ("independent_dqn_best.pt" if model_name == "dqn_indep" else "cooperative_dqn_best.pt")
        eps = 1.0
        try:
            for ep in range(1, episodes + 1):
                cobs, info = mas.reset(seed=42 + ep)
                cobs = _mask_neighbors_if_needed(cobs, mas, mask_neighbors)
                while True:
                    acts = agent_sys.select_actions(cobs, action_masks=info["agent_action_masks"], epsilon=eps)
                    sout = mas.step(acts)
                    ncobs = _mask_neighbors_if_needed(sout["cooperative_observations"], mas, mask_neighbors)
                    rews = {aid: sout["rewards"][aid]["coop_reward"] for aid in mas.agents}
                    agent_sys.store_transitions(cobs, acts, rews, ncobs, sout["terminated"], sout["action_masks"])
                    if len(next(iter(agent_sys.agents.values())).replay_buffer) >= 128:
                        agent_sys.update_all()
                    cobs = ncobs
                    info = sout["info"]
                    if sout["done"]:
                        break
                eps = max(0.05, eps * 0.90)
                if ep % 10 == 0 or ep == episodes:
                    vcobs, _ = eval_mas.reset(seed=val_seed)
                    vcobs = _mask_neighbors_if_needed(vcobs, eval_mas, mask_neighbors)
                    pfns = agent_sys.get_policy_fns(epsilon=0.0)
                    while True:
                        vacts = eval_mas.select_joint_actions(vcobs, mode="policy", policy_fns=pfns)
                        vsout = eval_mas.step(vacts)
                        vcobs = _mask_neighbors_if_needed(vsout["cooperative_observations"], eval_mas, mask_neighbors)
                        if vsout["done"]:
                            break
                    vrew = float(eval_mas.get_statistics_dataframe()["Episode_Coop_Reward"].sum())
                    if vsout["terminated"] and vrew > best_val:
                        best_val = vrew
                        agent_sys.save_checkpoint(best_path, metadata={"episode": ep, "val_seed": val_seed, "val_reward": vrew})
                    print(f"[{model_name}] Ep {ep:02d}/{episodes} | eps={eps:.3f} | ValReward(seed={val_seed})={vrew:.3f}")
        finally:
            train_env.close()
            eval_env.close()
    elif model_name == "mappo":
        rollout_eps = max(1, int(rollout_episodes))
        agent_sys = MultiAgentPPO(
            mas=mas,
            hidden_dim=128,
            actor_lr=5e-4,
            critic_lr=1e-3,
            gamma=0.99,
            gae_lambda=0.95,
            clip_epsilon=0.2,
            ppo_epochs=6,
            mini_batch_size=64,
            entropy_coef=0.02,
            device="cpu",
            seed=42,
        )
        best_path = PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
        try:
            for ep in range(1, episodes + 1):
                cobs, info = mas.reset(seed=42 + ep)
                gobs = info["global_observation"]
                while True:
                    masks = info["agent_action_masks"]
                    acts, lps = agent_sys.select_actions(cobs, action_masks=masks, deterministic=False)
                    vals = agent_sys.evaluate_values(gobs)
                    sout = mas.step(acts)
                    rews = {aid: sout["rewards"][aid]["coop_reward"] for aid in mas.agents}
                    bvals = agent_sys.evaluate_values(sout["global_observation"]) if sout["truncated"] else None
                    agent_sys.store_step(cobs, gobs, acts, masks, lps, rews, vals, sout["terminated"], sout["truncated"], bvals)
                    cobs = sout["cooperative_observations"]
                    gobs = sout["global_observation"]
                    info = sout["info"]
                    if sout["done"]:
                        break
                if ep % rollout_eps == 0 or ep == episodes:
                    agent_sys.update_all()
                if ep % 10 == 0 or ep == episodes:
                    vcobs, _ = eval_mas.reset(seed=val_seed)
                    pfns = agent_sys.get_policy_fns(deterministic=True)
                    while True:
                        vacts = eval_mas.select_joint_actions(vcobs, mode="policy", policy_fns=pfns)
                        vsout = eval_mas.step(vacts)
                        vcobs = vsout["cooperative_observations"]
                        if vsout["done"]:
                            break
                    vrew = float(eval_mas.get_statistics_dataframe()["Episode_Coop_Reward"].sum())
                    if vsout["terminated"] and vrew > best_val:
                        best_val = vrew
                        agent_sys.save_checkpoint(
                            best_path,
                            metadata={
                                "episode": ep,
                                "val_seed": val_seed,
                                "val_reward": vrew,
                                "switch_penalty": switch_penalty,
                                "rollout_episodes": rollout_eps,
                            },
                        )
                    print(f"[mappo] Ep {ep:02d}/{episodes} | ValReward(seed={val_seed})={vrew:.3f}")
        finally:
            train_env.close()
            eval_env.close()
    print(f"Training complete. Best checkpoint saved to {best_path} (val_reward={best_val:.3f}).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cooperative MARL & XAI Traffic Signal Control CLI (Phase 3)")
    parser.add_argument("--mode", choices=["demo", "eval", "xai", "train"], default="demo")
    parser.add_argument("--model", choices=["dqn", "dqn_indep", "mappo", "all"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 102])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--val-seed", type=int, default=999)
    parser.add_argument("--switch-penalty", type=float, default=0.0)
    parser.add_argument("--rollout-episodes", type=int, default=4, help="Episodes per MAPPO update")
    parser.add_argument("--gui", action="store_true", help="Launch Eclipse SUMO-GUI")
    parser.add_argument("--delay", type=int, default=80, help="SUMO-GUI step delay in ms")
    parser.add_argument("--routes", type=str, default=None, help="Optional route XML under sumo_network/")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "eval":
        run_eval(args.seeds, args.routes, use_gui=args.gui, delay_ms=args.delay, model_name=args.model)
        return

    model_name = "dqn" if args.model is None else args.model
    if model_name == "all":
        parser.error("--model all is only supported with --mode eval.")

    if args.mode == "demo":
        run_demo(model_name, args.seed, args.gui, args.delay, args.routes)
    elif args.mode == "xai":
        run_xai(model_name, args.seed, use_gui=args.gui, delay_ms=args.delay, routes_file=args.routes)
    elif args.mode == "train":
        run_train(model_name, args.episodes, args.val_seed, args.switch_penalty, args.routes, args.rollout_episodes)


if __name__ == "__main__":
    main()
