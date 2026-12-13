# Cooperative Multi-Agent Reinforcement Learning for Adaptive Traffic Signal Control

A cooperative Multi-Agent Reinforcement Learning (MARL) and Explainable AI (XAI) framework for adaptive urban traffic signal control over an Eclipse SUMO 3×3 grid network (`5` signalized junctions: `A1`, `B0`, `B1`, `B2`, `C1`).

---

## Project Architecture & Repository Layout

```text
Phase 2/
├── models/
│   ├── dqn/
│   │   ├── cooperative_dqn_best.pt         # Best evaluation checkpoint (Double DQN)
│   │   └── cooperative_dqn_final.pt        # Final training checkpoint
│   └── ppo/
│       ├── ctde_mappo_best.pt              # Best evaluation checkpoint (CTDE MAPPO)
│       └── ctde_mappo_final.pt             # Final training checkpoint
├── notebooks/
│   ├── 01_environment_setup.ipynb          # SUMO & Python environment verification
│   ├── 02_traffic_simulation.ipynb         # 3x3 network & traffic demand analysis
│   ├── 03_fixed_time_baseline.ipynb        # Native SUMO fixed-time baseline benchmark
│   ├── 04_rl_environment.ipynb             # MultiAgentSumoEnv space, transition & reward validation
│   ├── 05_multi_agent_system.ipynb         # Topology-aware neighbor communication & CTDE setup
│   ├── 06_dqn_agents.ipynb                 # Cooperative Multi-Agent Double DQN training & eval
│   ├── 07_mappo_agents.ipynb               # CTDE Multi-Agent PPO (MAPPO) training & eval
│   ├── 08_evaluation.ipynb                 # 10-seed matched evaluation & significance tests
│   ├── 09_explainable_ai.ipynb             # SHAP, Surrogate Rule Trees, Saliency & Counterfactuals
│   └── 10_final_integration.ipynb          # End-to-end demo (with SUMO-GUI toggle) & XAI panel
├── reports/
│   ├── evaluation/
│   │   └── evaluation_summary.md           # Quantitative controller comparison summary
│   └── implementation_report.md            # Complete Phase 2 implementation report
├── results/
│   ├── dqn/                                # Double DQN training & 10-seed evaluation logs/plots
│   ├── evaluation/                         # Cross-controller comparison CSVs & plots
│   ├── final_demo/                         # Live demo step traces & integrated dashboard plots
│   ├── fixed_time/                         # Fixed-time baseline simulation metrics & plots
│   ├── multi_agent_system/                 # Neighbor communication & CTDE verification artifacts
│   ├── ppo/                                # CTDE MAPPO training & 10-seed evaluation logs/plots
│   ├── rl_environment/                     # Environment validation & phase mapping logs
│   └── xai/                                # SHAP, tree rules, saliency & counterfactual CSVs/plots
├── src/
│   ├── __init__.py
│   ├── env.py                              # MultiAgentSumoEnv (BoxSpace, DiscreteSpace, safety masks)
│   ├── agents.py                           # TrafficSignalAgent & MultiAgentSystem (neighbor messaging)
│   ├── dqn.py                              # Cooperative Multi-Agent Double DQN
│   ├── mappo.py                            # CTDE Multi-Agent PPO (decentralized actors + global critic)
│   └── xai.py                              # KernelSHAP, Surrogate Trees, Gradient Saliency & Counterfactuals
├── sumo_network/
│   ├── signalized_network.net.xml          # 3x3 SUMO road & traffic-light network
│   ├── test_routes.rou.xml                 # 250-vehicle traffic demand routes
│   └── fixed_time.sumocfg                  # SUMO simulation configuration
├── README.md
└── requirements.txt
```

---

## Setup & Installation

1. **Install Eclipse SUMO** and set `SUMO_HOME` (with `sumo` and `sumo-gui` available on `PATH`).
2. **Install Python dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute Notebooks in Order (`01` through `10`):**
   - `01`–`03`: Environment verification, SUMO traffic demand inspection, and Fixed-Time baseline.
   - `04`–`05`: Multi-agent RL environment validation and topology-driven neighbor communication architecture.
   - `06`–`07`: Training and 10-seed evaluation of **Cooperative Double DQN** and **CTDE MAPPO**.
   - `08`–`09`: Unified 4-controller evaluation (`08`) and multi-method XAI interpretability suite (`09`).
   - `10`: Integrated end-to-end demonstration and real-time XAI explanation panel.

---

## Running the Live Eclipse SUMO-GUI Demo

1. Open `notebooks/10_final_integration.ipynb`.
2. In **Cell 2**, change:
   ```python
   USE_GUI = True
   GUI_DELAY_MS = 80
   ```
3. Run all cells. Eclipse SUMO-GUI will launch and visualize vehicles controlled simultaneously by the five trained cooperative RL agents (`Agent_A1`, `Agent_B0`, `Agent_B1`, `Agent_B2`, `Agent_C1`), followed by real-time SHAP, decision-rule, and counterfactual explanations.

---

## Key Verified Results (10 Matched Seeds `[42, 101..109]`)

| Controller | Clearance Rate | Coop Reward (Mean ± Std) | Mean Network Queue (Veh) | Queue Reduction vs Fixed-Time | Mean Wait (veh-s) |
|---|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | 100.0% | `-51.63 ± 2.02` | `5.54 ± 0.21` | `0.0%` | `53.39` |
| Cooperative Heuristic | 100.0% | `-12.48 ± 1.07` | `1.76 ± 0.16` | `68.2%` | `6.09` |
| **Cooperative Double DQN** | **100.0%** | **`-11.27 ± 0.84`** | **`1.58 ± 0.11`** | **`71.4%`** | **`5.77`** |
| **CTDE MAPPO** | **100.0%** | `-12.48 ± 0.72` | `1.74 ± 0.10` | `68.6%` | `6.29` |
