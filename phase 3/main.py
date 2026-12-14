"""
Command-Line Entry Point for Cooperative MARL & XAI Traffic Signal Control.

Examples:
    python main.py --mode demo --seed 42
    python main.py --mode demo --model mappo --gui --delay 80
    python main.py --mode eval --seeds 42 101 102
    python main.py --mode xai --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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


def run_demo(model_name: str, seed: int, use_gui: bool, delay_ms: int, routes_file: str | None) -> None:
    env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT,
        use_gui=use_gui,
        gui_delay=delay_ms,
        routes_file=routes_file,
    )
    mas = MultiAgentSystem(env=env, seed=seed)

    if model_name == "dqn":
        ckpt = PROJECT_ROOT / "models" / "dqn" / "cooperative_dqn_best.pt"
        policy_sys = MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        policy_fns = policy_sys.get_policy_fns(epsilon=0.0)
        label = "Cooperative Double DQN"
    elif model_name == "mappo":
        ckpt = PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
        policy_sys = MultiAgentPPO.load_checkpoint(ckpt, device="cpu", seed=seed)
        policy_fns = policy_sys.get_policy_fns(deterministic=True)
        label = "CTDE MAPPO"
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    queues = []
    try:
        coop_obs, info = mas.reset(seed=seed)
        while True:
            actions = mas.select_joint_actions(coop_obs, mode="policy", policy_fns=policy_fns)
            out = mas.step(actions)
            coop_obs = out["cooperative_observations"]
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


def run_eval(seeds: list[int], routes_file: str | None) -> None:
    for m in ("dqn", "mappo"):
        for s in seeds:
            run_demo(m, seed=s, use_gui=True, delay_ms=0, routes_file=routes_file)


def run_xai(model_name: str, seed: int) -> None:
    env = MultiAgentSumoEnv(project_root=PROJECT_ROOT, use_gui=True)
    mas = MultiAgentSystem(env=env, seed=seed)
    ckpt = (
        PROJECT_ROOT / "models" / "dqn" / "cooperative_dqn_best.pt"
        if model_name == "dqn"
        else PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
    )
    model_sys = (
        MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        if model_name == "dqn"
        else MultiAgentPPO.load_checkpoint(ckpt, device="cpu", seed=seed)
    )
    traj = collect_policy_trajectories(mas, model_sys, model_name, seeds=[seed])
    trees = fit_surrogate_rule_trees(traj, max_depth=3)
    hub = "Agent_B1"
    peak_i = int(np.argmax(traj[hub]["meta"]["total_queue"].to_numpy()))
    x_peak = traj[hub]["X"][peak_i]
    fnames = traj[hub]["feature_names"]
    rule = match_tree_decision_path(trees["models"][hub], x_peak, fnames)
    cf = find_counterfactual_explanation(model_sys, model_name, hub, x_peak, fnames)
    print(f"XAI Snapshot ({model_name.upper()} @ {hub}, seed={seed}):")
    print("  Surrogate Rule:", rule["rule_string"])
    print(f"  Counterfactual: Action {cf['original_action']} -> {cf['target_action']} (flipped={cf['flipped']}, L2={cf['l2_distance']:.3f})")


def run_train(model_name: str, episodes: int, val_seed: int, switch_penalty: float, routes_file: str | None) -> None:
    """Train Cooperative Double DQN, Independent (No-Neighbor) DQN, or CTDE MAPPO."""
    train_env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT, use_gui=False, switch_penalty=switch_penalty, routes_file=routes_file
    )
    eval_env = MultiAgentSumoEnv(
        project_root=PROJECT_ROOT, use_gui=False, switch_penalty=0.0, routes_file=routes_file
    )
    mas = MultiAgentSystem(env=train_env, seed=42)
    eval_mas = MultiAgentSystem(env=eval_env, seed=42)

    def _mask_neighbors(obs_dict: dict) -> dict:
        if model_name != "dqn_indep":
            return obs_dict
        out = {}
        for aid, vec in obs_dict.items():
            v = vec.copy()
            v[mas.agents[aid].observation_dim:] = 0.0
            out[aid] = v
        return out

    best_val = -float("inf")
    if model_name in ("dqn", "dqn_indep"):
        agent_sys = MultiAgentDQN(mas=mas, hidden_dim=128, lr=1e-3, gamma=0.99, tau=0.01, batch_size=64, buffer_capacity=25000, device="cpu", seed=42)
        ckpt_dir = PROJECT_ROOT / "models" / ("dqn_independent" if model_name == "dqn_indep" else "dqn")
        best_path = ckpt_dir / ("independent_dqn_best.pt" if model_name == "dqn_indep" else "cooperative_dqn_best.pt")
        eps = 1.0
        try:
            for ep in range(1, episodes + 1):
                cobs, info = mas.reset(seed=42 + ep)
                cobs = _mask_neighbors(cobs)
                while True:
                    acts = agent_sys.select_actions(cobs, action_masks=info["agent_action_masks"], epsilon=eps)
                    sout = mas.step(acts)
                    ncobs = _mask_neighbors(sout["cooperative_observations"])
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
                    vcobs = _mask_neighbors(vcobs)
                    pfns = agent_sys.get_policy_fns(epsilon=0.0)
                    while True:
                        vacts = eval_mas.select_joint_actions(vcobs, mode="policy", policy_fns=pfns)
                        vsout = eval_mas.step(vacts)
                        vcobs = _mask_neighbors(vsout["cooperative_observations"])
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
        agent_sys = MultiAgentPPO(mas=mas, hidden_dim=128, actor_lr=5e-4, critic_lr=1e-3, gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, ppo_epochs=8, mini_batch_size=64, entropy_coef=0.015, device="cpu", seed=42)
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
                        agent_sys.save_checkpoint(best_path, metadata={"episode": ep, "val_seed": val_seed, "val_reward": vrew})
                    print(f"[mappo] Ep {ep:02d}/{episodes} | ValReward(seed={val_seed})={vrew:.3f}")
        finally:
            train_env.close()
            eval_env.close()
    print(f"Training complete. Best checkpoint saved to {best_path} (val_reward={best_val:.3f}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cooperative MARL & XAI Traffic Signal Control CLI")
    parser.add_argument("--mode", choices=["demo", "eval", "xai", "train"], default="demo")
    parser.add_argument("--model", choices=["dqn", "mappo", "dqn_indep"], default="dqn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 102])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--val-seed", type=int, default=999)
    parser.add_argument("--switch-penalty", type=float, default=0.0)
    parser.add_argument("--gui", action="store_true", help="Launch Eclipse SUMO-GUI")
    parser.add_argument("--delay", type=int, default=80, help="SUMO-GUI step delay in ms")
    parser.add_argument("--routes", type=str, default=None, help="Optional route XML under sumo_network/")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.model, args.seed, args.gui, args.delay, args.routes)
    elif args.mode == "eval":
        run_eval(args.seeds, args.routes)
    elif args.mode == "xai":
        run_xai(args.model, args.seed)
    elif args.mode == "train":
        run_train(args.model, args.episodes, args.val_seed, args.switch_penalty, args.routes)


if __name__ == "__main__":
    main()
