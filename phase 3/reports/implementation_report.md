# Phase 3 Final Report — Cooperative Multi-Agent RL & Explainable AI for Adaptive Traffic Signal Control

---

## 1. Project Overview and Experimental Protocol

This Phase 3 report consolidates the complete **Cooperative Multi-Agent Reinforcement Learning (MARL)** and **Explainable AI (XAI)** traffic signal control system over an Eclipse SUMO 3×3 urban road network (`5` signalized junctions: `A1`, `B0`, `B1`, `B2`, `C1`).

To guarantee a **strictly fair, leak-free comparison**, Phase 3 enforces an identical training and validation protocol across all learned policies:
- **Identical Training Budget:** `100` training episodes for Cooperative Double DQN, Independent (No-Neighbor) Double DQN, and CTDE MAPPO (`100` per-episode PPO updates).
- **Identical Unmodified Reward:** `switch_penalty = 0.0`, `reward_scale = 20.0`, `coop_weight = 0.3`, clipped local rewards in `[-1.0, 1.0]`.
- **Disjoint Validation Seed (`VAL_SEED = 999`):** Best checkpoints (`*_best.pt`) are selected solely on `VAL_SEED = 999`, completely disjoint from the `10` held-out evaluation seeds (`[42, 101..109]`).

---

## 2. System Architecture & Multi-Agent Design

- **Environment (`src/env.py`):** Synchronized 5-second decision intervals, automatic 3-second yellow transitions, 5-second minimum green action masks, normalized local observations (`11` dims for 3-approach junctions `A1, B0, B2, C1`; `14` dims for 4-approach central hub `B1`), and a `61`-dimensional global state vector.
- **Cooperative Agents (`src/agents.py`):** Five `TrafficSignalAgent` instances exchange compact 4-feature summaries (`[queue_mean, wait_mean, vehicles_mean, current_phase]`) strictly with directly connected road neighbors, yielding `15`-dim (peripheral) and `30`-dim (central hub `B1`) cooperative state vectors.
- **CLI & Verification (`main.py`, `tests/smoke_test.py`):** Full command-line support for `--mode train|demo|eval|xai` and `--gui` live SUMO-GUI visualization.

---

## 3. RL Techniques & Convergence (Notebooks 06–07)

| Algorithm | Budget & Update Rule | Initial 5-Ep Reward | Final 10-Ep Reward | Best Train Reward | Reward Gain | Queue Reduction |
|---|---|---:|---:|---:|---:|---:|
| **Cooperative Double DQN** (`src/dqn.py`) | 100 ep, per-step off-policy Bellman (`tau=0.01`) | `-23.47` | `-12.76 ± 0.86` | `-9.77` (Ep 67) | `+47.3%` | `-40.3%` |
| **CTDE MAPPO** (`src/mappo.py`) | 100 ep, 100 per-ep PPO updates, `61`-dim critic | `-29.61` | **`-12.26 ± 0.86`** | `-9.78` (Ep 60) | **`+58.7%`** | **`-50.6%`** |

- **Why Double DQN and MAPPO Differ:** Off-policy Double DQN performs gradient updates at every step (~`12,000` updates over 100 episodes) with a `25,000`-transition replay buffer, enabling finer queue-threshold discrimination (`231.5` switches/ep, `1.60` mean queue) than 100-update on-policy MAPPO (`304.6` switches/ep, `1.73` mean queue). Conversely, MAPPO's smaller Tanh actors execute faster in isolated PyTorch forward passes (`0.182 ms/step` vs `0.206 ms/step`).

---

## 4. Quantitative Evaluation, True Cooperation Ablation & Multi-Demand Scaling (Notebook 08)

### 4.1 10-Seed Held-Out Comparison (`250` Vehicles, `[42, 101..109]`)

| Controller | Clearance | Coop Reward (Mean ± Std) | Mean Queue (Veh) | Queue Red. vs FT | Mean Wait (veh-s) | Duration (s) | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | 100.0% | `-51.63 ± 2.02` | `5.54 ± 0.21` | `0.0%` | `53.39` | `627.5` | `101.0` |
| Cooperative Heuristic | 100.0% | `-12.48 ± 1.07` | `1.76 ± 0.16` | `68.2%` | `6.09` | `603.0` | `161.9` |
| **Cooperative Double DQN** | **100.0%** | **`-11.36 ± 1.01`** | **`1.60 ± 0.14`** | **`71.1%`** | **`5.84`** | **`598.7`** | `231.5` |
| CTDE MAPPO | 100.0% | `-12.50 ± 0.75` | `1.73 ± 0.11` | `68.7%` | `6.14` | `611.3` | `304.6` |

- Paired *t*-tests confirm statistically significant gains over Fixed-Time for Double DQN (`p = 6.49e-13`) and CTDE MAPPO (`p = 1.01e-12`). Under identical 100-episode budgets, Double DQN also significantly outperforms the Cooperative Heuristic (`p = 0.0476`) and CTDE MAPPO (`p = 0.0302`).

### 4.2 True Cooperation Ablation & Controlled Inference Timing (`10` Seeds)

| Model / Variant | Communication Protocol | Coop Reward (Mean ± Std) | Mean Queue (Veh) | Mean Wait (veh-s) | Duration (s) |
|---|---|---:|---:|---:|---:|
| **Cooperative Double DQN** | **Trained & Eval With Neighbors** | **`-11.36 ± 1.01`** | **`1.60`** | `5.84` | **`598.7`** |
| Independent Double DQN | Trained & Eval Without Neighbors | `-11.88 ± 0.91` | `1.67` | `5.91` | `602.8` |
| Cooperative Double DQN | Neighbors Masked OFF at Eval Only | `-12.43 ± 1.13` | `1.71` | `6.57` | `608.9` |
| CTDE MAPPO | Trained & Eval With Neighbors | `-12.50 ± 0.75` | `1.73` | `6.14` | `611.3` |
| CTDE MAPPO | Neighbors Masked OFF at Eval Only | `-12.49 ± 0.78` | `1.74` | `6.35` | `605.0` |

- **Interpretation:** Cooperative Double DQN outperforms both the independently trained No-Neighbor DQN (`-11.36` vs `-11.88`, `1.60` vs `1.67` queue) and test-time masked DQN (`-12.43`), demonstrating genuine training benefit from neighbor communication as well as policy reliance on neighbor messages. In contrast, 100-episode MAPPO performs nearly identically with neighbors masked (`-12.49` vs `-12.50`), showing its policy relies primarily on local phase timing.
- **Controlled Inference Timing (`1,000` isolated `torch.no_grad()` steps):** Double DQN averages `0.206 ms/joint step` and CTDE MAPPO averages `0.182 ms/joint step` (full episode times `1.71s` vs `1.72s` are dominated by SUMO TraCI overhead).

### 4.3 5-Seed Multi-Demand Generalization (`[42, 101..104]`)

| Scenario | Fixed-Time Queue / Wait | Heuristic Queue / Wait | Double DQN Queue / Wait | CTDE MAPPO Queue / Wait |
|---|---:|---:|---:|---:|
| **Light (`100` veh, 5 seeds)** | `2.27` / `21.20s` | **`0.65`** / **`2.17s`** | `0.65` / `2.58s` | `0.73` / `2.51s` |
| **Standard (`250` veh, 10 seeds)** | `5.54` / `53.39s` | `1.76` / `6.09s` | **`1.60`** / **`5.84s`** | `1.73` / `6.14s` |
| **Heavy (`500` veh, 5 seeds)** | `17.25` / `179.48s` | **`7.16`** / **`28.32s`** | `7.44` / `29.67s` | `8.12` / `31.31s` |

All controllers achieve `100.0%` clearance across all three regimes. Under `500`-vehicle heavy demand, Double DQN cuts mean queue by `56.9%` (`17.25 -> 7.44`) and wait by `83.5%` (`179.48s -> 29.67s`) vs. Fixed-Time.

---

## 5. Explainable AI (XAI) Findings (Notebook 09)

- **SHAP (`KernelExplainer`):** At central hub `Agent_B1`, neighbor messages (`nbr_*`) account for **`36.67%`** of SHAP attribution under Double DQN (`28.25%` at `C1`, `26.00%` at `B0`) and **`31.52%`** under CTDE MAPPO (`53.64%` at `C1`, `29.66%` at `B0`).
- **Surrogate Rule Trees (`max_depth <= 3`):** Out-of-sample test fidelity reaches **`72.2%–88.2%`** (Double DQN) and **`96.2%–100.0%`** (MAPPO, depth `1–3`).
- **Gradient Saliency & Counterfactuals:** Centered Input×Gradient saliency correlates strongly with SHAP across all junctions (Spearman `rho = 0.750–0.890` for Double DQN, `p < 0.002`; `0.657–0.921` for MAPPO, `p < 0.001`). Counterfactual perturbations cleanly flip peak-congestion `Agent_B1` decisions (`L2 = 0.164` DQN via `queue_B2B1` & `wait_B0B1`; `L2 = 0.258` MAPPO via `nbr_B2_wait_mean` & `wait_B0B1`).

---

## 6. Live Demo (`Notebook 10`) & Limitations

- **Seed `42` Integrated Demo:** Double DQN cleared `250/250` vehicles in `599.0s` (`1.70` mean queue, `-11.99` reward, `229` switches) and CTDE MAPPO cleared `250/250` in `616.0s` (`1.61` mean queue, `-11.75` reward, `305` switches). Live SUMO-GUI playback runs via `USE_GUI = True` or `python main.py --mode demo --gui`.
- **Limitations:**
  1. Experiments use a single symmetric 3×3 grid (`5` junctions) and train on the `250`-vehicle profile only; under `500`-vehicle heavy demand, the Cooperative Heuristic (`7.16` queue) slightly edges out `250`-trained Double DQN (`7.44`) and MAPPO (`8.12`).
  2. Validation checkpointing used a single disjoint seed (`VAL_SEED = 999`) rather than a multi-seed validation average, and Light/Heavy demand tests used `5` seeds (`[42, 101..104]`).
  3. On a 5-second decision interval, MAPPO still exhibits frequent switching (`304.6` vs `231.5` switches/ep) and high surrogate tree simplicity (`1.0` fidelity on 4 agents).
