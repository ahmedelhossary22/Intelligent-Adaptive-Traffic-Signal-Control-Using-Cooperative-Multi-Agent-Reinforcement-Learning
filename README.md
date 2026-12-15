# Intelligent Adaptive Traffic Signal Control Using Cooperative Multi-Agent Reinforcement Learning

A cooperative Multi-Agent Reinforcement Learning (MARL) and Explainable AI (XAI) traffic signal control framework over an Eclipse SUMO 3×3 grid (`5` signalized junctions: `A1`, `B0`, `B1`, `B2`, `C1`).

---

## Repository Structure: Phase 2 vs. Phase 3

This repository preserves both project submission phases:

| Directory | Phase | Description | Status |
|---|---|---|---|
| **`phase 3/`** | **Phase 3 (Final Recommended Submission)** | `100`-episode leak-free training (`VAL_SEED=999`), Cooperative Double DQN, Independent (No-Neighbor) DQN ablation, CTDE MAPPO, 10-seed evaluation, multi-demand scaling (`100`/`250`/`500` vehicles), 4 XAI methods, and `Phase_3_Final_Report.pdf`. | **Recommended for grading & demo** |
| **`.` (Root)** | **Phase 2 (50%+ Functional Prototype)** | Initial `40`-episode Cooperative Double DQN and CTDE MAPPO prototype, notebooks `01`–`10`, `reports/implementation_report.md`, and `main.py` (`demo`/`eval`/`xai`). | Preserved historical milestone |

---

## Prerequisites

1. **Eclipse SUMO** installed with `SUMO_HOME` set in your environment variables (e.g., `C:\Program Files (x86)\Eclipse\Sumo`).
2. **Python 3.10+** with dependencies installed:
   ```bash
   pip install -r "phase 3/requirements.txt"
   ```

---

## Quick Start (Recommended: Phase 3)

Run all Phase 3 commands from inside the `phase 3/` directory:

```bash
cd "phase 3"

# Offline unit tests (no SUMO/GPU required)
python tests/unit_tests.py

# Full SUMO + PyTorch end-to-end smoke test (requires SUMO_HOME + torch)
python tests/smoke_test.py
```

### Phase 3 CLI Usage (`phase 3/main.py`)
```bash
cd "phase 3"

# Run demos (headless by default; add --gui --delay 80 for live Eclipse SUMO-GUI)
python main.py --mode demo --model dqn --seed 42
python main.py --mode demo --model dqn_indep --seed 42
python main.py --mode demo --model mappo --gui --delay 80
python main.py --mode demo --model dqn --routes heavy_routes.rou.xml

# Run headless evaluation (all models or a single model)
python main.py --mode eval --seeds 42 101 102
python main.py --mode eval --model dqn --seeds 42 101 102

# Run XAI snapshot (Surrogate Rules + Counterfactuals)
python main.py --mode xai --model dqn --seed 42
python main.py --mode xai --model dqn_indep --seed 42

# Train from scratch (100 episodes, disjoint VAL_SEED=999)
python main.py --mode train --model dqn --episodes 100 --val-seed 999
python main.py --mode train --model dqn_indep --episodes 100 --val-seed 999
python main.py --mode train --model mappo --episodes 100 --val-seed 999 --rollout-episodes 4 --switch-penalty 0.02
```

### Phase 2 CLI Usage (Root `main.py`)
```bash
# From repository root (Phase 2 checkpoints)
python main.py --mode demo --model dqn --seed 42
python main.py --mode eval --seeds 42 101 102
python main.py --mode xai --model dqn --seed 42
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

*(Phase 2 baseline results are documented in [reports/implementation_report.md](reports/implementation_report.md); Phase 3 results and limitations are documented in [phase 3/reports/implementation_report.md](phase%203/reports/implementation_report.md).)*
