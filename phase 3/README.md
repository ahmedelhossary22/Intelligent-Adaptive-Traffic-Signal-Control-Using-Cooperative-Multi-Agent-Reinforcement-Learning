# Phase 3 — Cooperative Multi-Agent RL & Explainable AI for Adaptive Traffic Signal Control

A cooperative Multi-Agent Reinforcement Learning (MARL) and Explainable AI (XAI) traffic signal control framework over an Eclipse SUMO 3×3 grid (`5` signalized junctions: `A1`, `B0`, `B1`, `B2`, `C1`), trained and evaluated under a like-for-like, leak-free experimental protocol (`100` episodes, `switch_penalty = 0.0`, disjoint validation `VAL_SEED = 999`).

---

## Project Architecture & Layout

```text
Phase 3/
├── main.py                                 # Unified CLI (train / demo / eval / xai)
├── README.md
├── requirements.txt
├── models/
│   ├── dqn/cooperative_dqn_best.pt         # Cooperative Double DQN (VAL_SEED = 999)
│   ├── dqn_independent/independent_dqn_best.pt  # No-Neighbor Independent Double DQN
│   └── ppo/ctde_mappo_best.pt              # CTDE MAPPO (VAL_SEED = 999)
├── notebooks/
│   ├── 01_environment_setup.ipynb
│   ├── 02_traffic_simulation.ipynb
│   ├── 03_fixed_time_baseline.ipynb
│   ├── 04_rl_environment.ipynb
│   ├── 05_multi_agent_system.ipynb
│   ├── 06_dqn_agents.ipynb                 # 100 ep, switch_penalty=0.0, VAL_SEED=999
│   ├── 07_mappo_agents.ipynb               # 100 ep, switch_penalty=0.0, VAL_SEED=999
│   ├── 08_evaluation.ipynb                 # 10-seed eval, true coop ablation, timing, multi-demand
│   ├── 09_explainable_ai.ipynb             # SHAP, Rule Trees, Saliency & Counterfactuals
│   └── 10_final_integration.ipynb          # Live SUMO-GUI toggle & integrated XAI demo
├── reports/
│   ├── Phase_3_Final_Report.pdf            # Formatted final submission PDF report
│   ├── implementation_report.md            # Complete Phase 3 report (Markdown)
│   └── evaluation/evaluation_summary.md
├── results/                                # Exported CSVs & plots across all stages
├── src/                                    # Modular Python source (env, agents, dqn, mappo, xai)
├── sumo_network/                           # 3x3 network + 100 / 250 / 500-vehicle route files
└── tests/
    └── smoke_test.py                       # Fast end-to-end verification test
```

---

## Quick Start

```bash
pip install -r requirements.txt
python tests/unit_tests.py   # Offline unit tests (no SUMO/GPU required)
python tests/smoke_test.py   # Full SUMO + PyTorch smoke test (requires SUMO_HOME)
```

### CLI Usage (`main.py`)
```bash
# Train from scratch (100 episodes, disjoint VAL_SEED=999)
python main.py --mode train --model dqn --episodes 100 --val-seed 999
python main.py --mode train --model dqn_indep --episodes 100 --val-seed 999
python main.py --mode train --model mappo --episodes 100 --val-seed 999 --rollout-episodes 4 --switch-penalty 0.02

# Run demos (headless by default; add --gui --delay 80 for live Eclipse SUMO-GUI)
python main.py --mode demo --model dqn --seed 42
python main.py --mode demo --model dqn_indep --seed 42
python main.py --mode demo --model mappo --gui --delay 80
python main.py --mode demo --model dqn --routes heavy_routes.rou.xml

# Run headless evaluation & XAI
python main.py --mode eval --seeds 42 101 102
python main.py --mode xai --model dqn --seed 42
python main.py --mode xai --model dqn_indep --seed 42
```

---

## Verified Phase 3 Results (`10` Test Seeds `[42, 101..109]`, Disjoint `VAL_SEED = 999`)

| Controller | Clearance | Coop Reward (Mean ± Std) | Mean Queue (Veh) | Queue Reduction | Mean Wait (veh-s) | Pure Inference (ms/step) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | `100.0%` | `-51.63 ± 2.02` | `5.54 ± 0.21` | `0.0%` | `53.39` | — |
| Cooperative Heuristic | `100.0%` | `-12.48 ± 1.07` | `1.76 ± 0.16` | `68.2%` | `6.09` | — |
| Independent DQN (Trained No-Neighbors) | `100.0%` | `-11.88 ± 0.91` | `1.67` | `69.8%` | `5.91` | — |
| **Cooperative Double DQN** | **`100.0%`** | **`-11.36 ± 1.01`** | **`1.60 ± 0.14`** | **`71.1%`** | **`5.84`** | `0.206` |
| **CTDE MAPPO** | **`100.0%`** | `-12.50 ± 0.75` | `1.73 ± 0.11` | `68.7%` | `6.14` | **`0.182`** |
