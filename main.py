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
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for 'dqn': {ckpt}")
        policy_sys = MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        policy_fns = policy_sys.get_policy_fns(epsilon=0.0)
        label = "Cooperative Double DQN"
    elif model_name == "mappo":
        ckpt = PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for 'mappo': {ckpt}")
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


def run_eval(seeds: list[int], routes_file: str | None, use_gui: bool = False, delay_ms: int = 0) -> None:
    for m in ("dqn", "mappo"):
        for s in seeds:
            run_demo(m, seed=s, use_gui=use_gui, delay_ms=delay_ms, routes_file=routes_file)


def run_xai(model_name: str, seed: int, use_gui: bool = False, delay_ms: int = 0) -> None:
    ckpt = (
        PROJECT_ROOT / "models" / "dqn" / "cooperative_dqn_best.pt"
        if model_name == "dqn"
        else PROJECT_ROOT / "models" / "ppo" / "ctde_mappo_best.pt"
    )
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint for '{model_name}': {ckpt}")
    model_sys = (
        MultiAgentDQN.load_checkpoint(ckpt, device="cpu", seed=seed)
        if model_name == "dqn"
        else MultiAgentPPO.load_checkpoint(ckpt, device="cpu", seed=seed)
    )
    env = MultiAgentSumoEnv(project_root=PROJECT_ROOT, use_gui=use_gui, gui_delay=delay_ms)
    mas = MultiAgentSystem(env=env, seed=seed)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Cooperative MARL & XAI Traffic Signal Control CLI")
    parser.add_argument("--mode", choices=["demo", "eval", "xai"], default="demo")
    parser.add_argument("--model", choices=["dqn", "mappo"], default="dqn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 102])
    parser.add_argument("--gui", action="store_true", help="Launch Eclipse SUMO-GUI")
    parser.add_argument("--delay", type=int, default=80, help="SUMO-GUI step delay in ms")
    parser.add_argument("--routes", type=str, default=None, help="Optional route XML under sumo_network/")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.model, args.seed, args.gui, args.delay, args.routes)
    elif args.mode == "eval":
        run_eval(args.seeds, args.routes, use_gui=args.gui, delay_ms=args.delay)
    elif args.mode == "xai":
        run_xai(args.model, args.seed, use_gui=args.gui, delay_ms=args.delay)


if __name__ == "__main__":
    main()

## python main.py --mode demo --model dqn --gui --delay 80; python main.py --mode demo --model mappo --gui --delay 80