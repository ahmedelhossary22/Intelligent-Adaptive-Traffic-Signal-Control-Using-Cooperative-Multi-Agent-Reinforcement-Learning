# Phase 2 Implementation Report — Cooperative Multi-Agent RL & Explainable AI for Adaptive Traffic Signal Control

---

## 1. Project Overview and Objectives

Urban traffic congestion creates substantial delays, wasted fuel, and queue spillback when intersections rely on static fixed-time signal plans. This project implements a complete **Cooperative Multi-Agent Reinforcement Learning (MARL)** and **Explainable AI (XAI)** traffic signal control framework over an Eclipse SUMO 3×3 urban road network (`sumo_network/signalized_network.net.xml`, `250` simulated vehicles).

### Primary Objectives
1. Construct a synchronized, safety-constrained multi-agent RL environment (`src/env.py`) with normalized local observations, a global network state vector, action masking, automatic 3-second yellow signal transitions, and bounded cooperative rewards.
2. Design a topology-aware cooperative multi-agent architecture (`src/agents.py`) in which five intersection agents exchange neighbor congestion summaries and follow **Centralized Training with Decentralized Execution (CTDE)**.
3. Implement, train, and compare two distinct MARL algorithms: **Cooperative Multi-Agent Double DQN** (`src/dqn.py`) and **CTDE Multi-Agent PPO (MAPPO)** (`src/mappo.py`).
4. Evaluate all controllers rigorously across 10 matched random seeds (`[42, 101..109]`) against Fixed-Time and Cooperative Heuristic baselines using multiple quantitative and statistical evaluation methods.
5. Integrate three complementary XAI techniques (`src/xai.py`)—**SHAP**, **Surrogate Rule-Based Decision Trees**, and **Input×Gradient Saliency + Counterfactual Explanations**—to verify neighbor communication usage and explain concrete signal decisions.

---

## 2. System Architecture

The software is structured cleanly into modular Python packages (`src/`), sequential notebooks (`notebooks/01`–`10`), trained checkpoints (`models/`), exported quantitative artifacts (`results/`), and documentation (`reports/`, `README.md`, `requirements.txt`):

```text
SUMO Traffic Simulation (3x3 Grid: A1, B0, B1, B2, C1)
                     |
                     v
   MultiAgentSumoEnv (src/env.py)
   - 5s decision interval, 3s auto yellow, 5s min-green mask
   - Normalized local states (11/14 dims) + Global state (61 dims)
   - Bounded cooperative reward: R_coop = 0.7 * R_local + 0.3 * R_shared
                     |
                     v
   MultiAgentSystem (src/agents.py)
   - Topology-derived neighbor message exchange (4 features/neighbor)
   - Cooperative observations: 15-dim (edge agents) / 30-dim (central hub B1)
   - CTDE packet routing (decentralized execution / centralized training)
          /                                      \
         v                                        v
Cooperative Double DQN (src/dqn.py)       CTDE MAPPO (src/mappo.py)
- 15/30 -> 128 -> 128 -> 2 Q-Nets        - Decentralized 15/30-dim Actors
- Polyak target net + Huber loss          - Centralized 61-dim Critics + GAE
          \                                      /
           v                                    v
        Evaluation (NB 08) & Multi-Method XAI (src/xai.py, NB 09)
                     |
                     v
        Integrated Live SUMO-GUI Demo (NB 10, USE_GUI toggle)
```

---

## 3. Description of the Implemented Agents

The network comprises five controlled signalized intersections operating concurrently in every 5-second decision cycle:

| Agent ID | Junction | Role | Connected Neighbors | Local State Dim | Cooperative State Dim | Action Space |
|---|---|---|---|---:|---:|---|
| `Agent_A1` | `A1` | West Arterial 3-Way Signal Controller | `B1` | `11` | `15` | `Discrete(2) {0, 1}` |
| `Agent_B0` | `B0` | South Arterial 3-Way Signal Controller | `B1` | `11` | `15` | `Discrete(2) {0, 1}` |
| `Agent_B1` | `B1` | Central 4-Way Hub Signal Controller | `A1, B0, B2, C1` | `14` | `30` | `Discrete(2) {0, 1}` |
| `Agent_B2` | `B2` | North Arterial 3-Way Signal Controller | `B1` | `11` | `15` | `Discrete(2) {0, 1}` |
| `Agent_C1` | `C1` | East Arterial 3-Way Signal Controller | `B1` | `11` | `15` | `Discrete(2) {0, 1}` |

### State, Action, Communication & Reward Formulation
- **Local State Space (`BoxSpace`, `[0.0, 1.0]`):** For each incoming edge (`3` edges at T-junctions `A1, B0, B2, C1`; `4` edges at 4-way hub `B1`), each agent observes normalized halting queue length, normalized waiting time, and normalized vehicle count (`3` traffic features per incoming edge), plus `current_phase` and `green_elapsed_norm` (`2` signal-state features).
- **Neighbor Communication (`4` features per neighbor):** Each agent broadcasts `[queue_mean, wait_mean, vehicles_mean, current_phase]` exclusively to directly connected road neighbors, yielding a `15`-dimensional cooperative vector for arterial agents (`11 + 4`) and `30`-dimensional cooperative vector for central hub `Agent_B1` (`14 + 4×4`).
- **Action Space (`DiscreteSpace(2)`):** Action `0` activates the first green phase and Action `1` activates the second green phase. Binary action masks enforce `min_green_duration = 5s`, and every phase change triggers an automatic `3s` yellow clearance interval.
- **Cooperative Reward Function:** Each junction computes a local congestion cost (`1.0 × total_queue + 0.05 × total_waiting_time`), improvement bonus (`0.5 × (prev_cost - curr_cost)`), and clipped scaled local reward `R_i_local` in `[-1.0, 1.0]`. Agents optimize the hybrid cooperative reward `R_i_coop = (1 - w) * R_i_local + w * R_shared` with `w = 0.3`.

---

## 4. Explanation of the Implemented RL Techniques

### 4.1 Cooperative Multi-Agent Double DQN (`src/dqn.py`, Notebook 06)
- **Architecture:** Five decentralized `QNetwork` MLPs (`[15 or 30] -> 128 (ReLU) -> 128 (ReLU) -> 2`) trained with experience replay (`capacity = 25,000`, `batch_size = 64`), Smooth L1 (Huber) loss, gradient clipping (`max_norm = 5.0`), and Polyak soft target updates (`tau = 0.01`, `gamma = 0.99`, `lr = 1e-3`).
- **Decoupled Target Selection:** Action selection uses the online network masked by valid green-phase constraints, while value estimation uses the target network and respects natural episode termination (`1.0 - terminated`).
- **Training Progression:** Over `40` training episodes (with epsilon decaying from `1.0` to `0.05` via `0.90`), cooperative reward improved by **45.2%** from an initial 5-episode mean of `-23.47` to `-12.87` over the final 10 episodes (best episode: `-10.96` at Episode 38), reducing training mean queue by **38.5%** (`2.88` to `1.77` vehicles).

### 4.2 CTDE Multi-Agent PPO / MAPPO (`src/mappo.py`, Notebook 07)
- **CTDE Architecture:** During decentralized execution, each agent uses an orthogonal-initialized `ActorNetwork` (`[15 or 30] -> 128 (Tanh) -> 128 (Tanh) -> 2`) taking only its local+neighbor cooperative observation. During centralized training, each agent pairs with a `CentralizedCritic` (`61 -> 128 (Tanh) -> 128 (Tanh) -> 1`) taking the full `61`-dimensional global network state vector.
- **Optimization:** `2`-episode rollouts are processed via Generalized Advantage Estimation (`gamma = 0.99`, `gae_lambda = 0.95`) with explicit truncation bootstrapping, clipped surrogate objective (`clip_epsilon = 0.2`), `6` PPO epochs (`mini_batch_size = 64`), `actor_lr = 5e-4`, `critic_lr = 1e-3`, and `entropy_coef = 0.01`.
- **Training Progression:** Over `40` training episodes, cooperative reward improved by **55.4%** from `-29.94` (initial 5 episodes) to `-13.35` (final 10 episodes, best episode: `-11.12` at Episode 26), reducing training mean queue by **46.7%** (`3.41` to `1.82` vehicles) with low late-stage variance (`std = 0.92`).

---

## 5. Evaluation Methods and Quantitative Results

All four control strategies were evaluated across `10` matched evaluation seeds (`[42, 101..109]`) in Notebook 08 (`results/evaluation/`):

1. **Cumulative Reward & Congestion Metrics**
2. **Vehicle Clearance / Success Rate**
3. **Training Convergence Analysis**
4. **Paired Statistical Significance Tests (Paired *t*-test & Wilcoxon Signed-Rank)**
5. **Per-Agent Reward Fairness Across All Five Junctions**
6. **Switching Overhead & Execution Runtime**

### Overall Controller Comparison (10 Matched Seeds)

| Controller | Clearance Rate | Coop Reward (Mean ± Std) | Mean Queue (Veh) | Queue Reduction vs Fixed-Time | Mean Wait (veh-s) | Sim Duration (s) | Mean Switches | Exec Time / Ep (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | 100.0% | `-51.63 ± 2.02` | `5.54 ± 0.21` | `0.0%` | `53.39` | `627.5` | `101.0` | `1.59` |
| Cooperative Heuristic | 100.0% | `-12.48 ± 1.07` | `1.76 ± 0.16` | `68.2%` | `6.09` | `603.0` | `161.9` | `1.50` |
| **Cooperative Double DQN** | **100.0%** | **`-11.27 ± 0.84`** | **`1.58 ± 0.11`** | **`71.4%`** | **`5.77`** | **`600.6`** | `228.0` | `4.35` |
| **CTDE MAPPO** | **100.0%** | `-12.48 ± 0.72` | `1.74 ± 0.10` | `68.6%` | `6.29` | `607.1` | `302.5` | `1.68` |

### Paired Statistical Significance Findings (`scipy.stats.ttest_rel`)
- **Cooperative Double DQN vs. Fixed-Time:** Reward gain `+40.37` (`t = 57.61`, `p = 7.20e-13`), Queue reduction `-3.96` vehicles (`t = -48.16`, `p = 3.60e-12`).
- **CTDE MAPPO vs. Fixed-Time:** Reward gain `+39.15` (`t = 49.76`, `p = 2.68e-12`), Queue reduction `-3.80` vehicles (`t = -47.10`, `p = 4.39e-12`).
- **Cooperative Double DQN vs. Cooperative Heuristic:** Statistically significant improvement in both reward (`p = 0.0183`) and mean queue (`p = 0.0181`).
- **Cooperative Double DQN vs. CTDE MAPPO:** Double DQN outperforms MAPPO on mean reward (`p = 0.0029`) and mean queue (`p = 0.0076`), while MAPPO executes faster per episode (`1.68s` vs `4.35s`) with tighter reward variance (`0.72` vs `0.84`).

### Per-Agent Mean Cooperative Reward
Every agent operates stably without collapse: under Double DQN, peripheral agents (`Agent_A1: -2.23`, `Agent_B0: -1.71`, `Agent_B2: -1.64`, `Agent_C1: -1.69`) and central hub `Agent_B1` (`-4.00`, handling 4 incoming approaches) all show substantial gains over Fixed-Time (`Agent_B1: -14.73`, peripheral `-7.49` to `-10.29`).

---

## 6. Explainable AI (XAI) Methods and Example Explanations

Implemented in `src/xai.py` and executed across `5` seeds (`[42, 101..104]`) in Notebook 09 (`results/xai/`):

### 6.1 SHAP (`KernelExplainer`) — Global, Local & Neighbor Communication Attribution
- **Quantitative Proof of Cooperation:** Across all 30 explained representative states per agent, connected neighbor messages (`nbr_*`) contribute **30.96%** of `Agent_B1` decisions, **28.92%** at `Agent_C1`, **22.52%** at `Agent_A1`, **20.48%** at `Agent_B0`, and **8.25%** at `Agent_B2` under Cooperative Double DQN. Under CTDE MAPPO, neighbor messages account for **17.31%** (`Agent_B0`), **10.79%** (`Agent_B2`), and **9.00%** (`Agent_B1`).

### 6.2 Surrogate Rule-Based Decision Trees (`DecisionTreeClassifier`, depth ≤ 3)
- **Out-of-Sample Policy Fidelity:** Distilled trees achieve **73.3%–89.0%** test accuracy on Cooperative Double DQN (`Agent_A1: 89.0%`, `Agent_B1: 80.5%`, `Agent_B0: 79.2%`) and **98.7%–100.0%** test accuracy on CTDE MAPPO (`100.0%` on `A1, B1, B2, C1`; `98.7%` on `B0`).
- **Extracted Rule Insights:** At central hub `Agent_B1`, Double DQN combines approach queues/waits with upstream neighbor demand (`nbr_C1_vehicles_mean`), whereas CTDE MAPPO distilled a phase-coordination strategy keyed directly on `nbr_C1_current_phase` (`IF nbr_C1_current_phase <= 0.500 THEN Action 1 ELSE Action 0`).

### 6.3 Input×Gradient Saliency & Counterfactual Explanations
- **Cross-Method Agreement:** Centered Input×Gradient saliency (`|d(score)/dx * (x - mean_x)|`) achieves strong positive Spearman rank correlation with KernelSHAP across every junction: **`rho = 0.761 – 0.900`** for Double DQN (`p < 0.001`) and **`rho = 0.906 – 0.981`** for CTDE MAPPO (`p < 1e-5`).
- **Counterfactual Example (`Agent_B1` Peak Congestion):** Minimal gradient-guided perturbations in `[0, 1]` cleanly flip `Agent_B1`'s action for both models (`Flipped = True`). Under Double DQN (`L2 = 0.168`), increasing West incoming volume (`vehicles_A1B1`: `0.100 -> 0.202`, `queue_A1B1`: `0.000 -> 0.090`) and `nbr_B2_wait_mean` (`0.000 -> 0.067`) flips `Action 0 -> Action 1`. Under CTDE MAPPO (`L2 = 0.606`), raising opposing N-S pressure (`nbr_B0_wait_mean`: `0.008 -> 0.189`, `wait_B0B1`: `0.000 -> 0.180`, `queue_B0B1`: `0.000 -> 0.180`) flips `Action 1 -> Action 0`.

---

## 7. Demonstration & Current Implementation Progress

### End-to-End Integration & Live SUMO-GUI Demonstration (`notebooks/10_final_integration.ipynb`)
Notebook 10 integrates `MultiAgentSumoEnv`, `MultiAgentSystem`, both trained checkpoints, and real-time SHAP/Tree/Counterfactual explanations into one interactive pipeline (configurable via `USE_GUI = True`, `GUI_DELAY_MS = 80` for live Eclipse SUMO-GUI visualization):

| Demo Run (`Seed = 42`) | Steps | Sim Duration (s) | Clearance Rate | Total Coop Reward | Mean Network Queue | Peak Queue |
|---|---:|---:|---:|---:|---:|---:|
| Cooperative Double DQN | `119` | `592.0` | `100.0%` (`250/250`) | `-11.35` | `1.61` | `6.0` |
| CTDE MAPPO | `123` | `615.0` | `100.0%` (`250/250`) | `-11.59` | `1.60` | `7.0` |

### Completion Status & Phase 3 Roadmap
- **Completed Deliverables:** Full modular `src/` codebase (`env.py`, `agents.py`, `dqn.py`, `mappo.py`, `xai.py`), executed notebooks `01` through `10`, trained Double DQN and CTDE MAPPO checkpoints, 10-seed statistical evaluation (`results/evaluation/`), multi-method XAI outputs (`results/xai/`), live demo traces (`results/final_demo/`), `requirements.txt`, `README.md`, and this report.
- **Future Phase 3 Extensions:** Scaling to variable peak/rush-hour traffic profiles and incident disruptions, extending hyperparameter sweeps over cooperative reward weight `w` and network depth, and evaluating emergency-vehicle preemption or multi-intersection green-wave corridors.
