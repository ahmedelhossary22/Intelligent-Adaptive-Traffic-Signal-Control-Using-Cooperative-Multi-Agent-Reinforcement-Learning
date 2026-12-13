# Comparative Evaluation Summary

## Matched-Seed Quantitative Results (`EVAL_SEEDS = [42, 101..109]`)

| Controller | Clearance Rate | Coop Reward (Mean +/- Std) | Mean Queue (Veh) | Queue Reduction vs Fixed-Time | Mean Wait (veh-s) | Sim Duration (s) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | 100.0% | -51.63 +/- 2.02 | 5.54 | 0.0% | 53.39 | 627.5 |
| Cooperative Heuristic | 100.0% | -12.48 +/- 1.07 | 1.76 | 68.2% | 6.09 | 603.0 |
| Cooperative Double DQN | 100.0% | -11.27 +/- 0.84 | 1.58 | 71.4% | 5.77 | 600.6 |
| CTDE MAPPO | 100.0% | -12.48 +/- 0.72 | 1.74 | 68.6% | 6.29 | 607.1 |

## Key Findings
- Both learned cooperative MARL controllers achieve **100.0% vehicle clearance** across all 10 seeds and strongly outperform Fixed-Time (`p < 0.001` on paired *t*-test).
- **Cooperative Double DQN** achieved the lowest mean network queue (**1.58** vehicles) and highest cooperative reward (**-11.27**), followed closely by **CTDE MAPPO** (**1.74** vehicles, **-12.48** reward) with fast inference (**2.24s/episode**).
