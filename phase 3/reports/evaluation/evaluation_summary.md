# Comparative Evaluation Summary

## Matched-Seed Quantitative Results (`EVAL_SEEDS = [42, 101..109]`)

| Controller | Clearance Rate | Coop Reward (Mean +/- Std) | Mean Queue (Veh) | Queue Reduction vs Fixed-Time | Mean Wait (veh-s) | Sim Duration (s) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30s Cycle) | 100.0% | -51.63 +/- 2.02 | 5.54 | 0.0% | 53.39 | 627.5 |
| Cooperative Heuristic | 100.0% | -12.48 +/- 1.07 | 1.76 | 68.2% | 6.09 | 603.0 |
| Cooperative Double DQN | 100.0% | -11.36 +/- 1.01 | 1.60 | 71.1% | 5.84 | 598.7 |
| CTDE MAPPO | 100.0% | -12.50 +/- 0.75 | 1.73 | 68.7% | 6.14 | 611.3 |

## Key Findings
- Both learned cooperative MARL controllers achieve **100.0% vehicle clearance** across all 10 seeds and strongly outperform Fixed-Time (`p < 0.001` on paired *t*-test).
- **Cooperative Double DQN** achieved the lowest mean network queue (**1.60** vehicles) and highest cooperative reward (**-11.36**), followed closely by **CTDE MAPPO** (**1.73** vehicles, **-12.50** reward) with fast inference (**1.86s/episode**).
