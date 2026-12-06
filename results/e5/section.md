9x9 mazes (wall density 0.35, 2 traps). Test set: 50 unseen mazes (generator seeds 6000-6049); training mazes come from a disjoint range starting at 5000. Each DQN: 400,000 env steps in total, 10 seeds. Per seed, metrics are averaged over test mazes; table shows mean ± std [95% bootstrap CI] over seeds. *Solved* = fraction of mazes with exact success probability >= 0.95.

| Method | Env steps on each test maze | Success prob. | Mazes solved | Path gap vs A* (solved) | Regret |
|---|---|---|---|---|---|
| A*/BFS (needs the full map) | 0 (planning) | 1.000 | 1.000 (50/50) | 0 | — |
| DQN trained on N=10 mazes (zero-shot) | 0 | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] | n/a | 92.46 ± 11.68 [84.94, 99.37] |
| DQN trained on N=100 mazes (zero-shot) | 0 | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] | n/a | 75.97 ± 10.54 [69.60, 82.71] |
| DQN trained on N=1000 mazes (zero-shot) | 0 | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] | n/a | 70.22 ± 9.98 [63.92, 76.13] |
| Q-learning from scratch on each test maze | 1,000 | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] | n/a | 44.21 ± 2.50 [42.66, 45.76] |
| Q-learning from scratch on each test maze | 2,000 | 0.008 ± 0.013 [0.000, 0.016] | 0.008 ± 0.013 [0.000, 0.016] | n/a | 36.53 ± 1.11 [35.89, 37.25] |
| Q-learning from scratch on each test maze | 5,000 | 0.292 ± 0.018 [0.280, 0.302] | 0.292 ± 0.018 [0.280, 0.302] | n/a | 22.59 ± 1.34 [21.84, 23.46] |
| Q-learning from scratch on each test maze | 10,000 | 0.942 ± 0.011 [0.936, 0.948] | 0.942 ± 0.011 [0.936, 0.948] | n/a | 1.00 ± 0.24 [0.87, 1.15] |
| Q-learning from scratch on each test maze | 20,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.00 ± 0.00 [0.00, 0.00] |
| Q-learning from scratch on each test maze | 50,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.00 ± 0.00 [0.00, 0.00] |
| Dyna-Q from scratch on each test maze | 1,000 | 0.074 ± 0.018 [0.062, 0.084] | 0.074 ± 0.018 [0.062, 0.084] | n/a | 57.29 ± 3.21 [55.53, 59.45] |
| Dyna-Q from scratch on each test maze | 2,000 | 0.642 ± 0.059 [0.604, 0.676] | 0.642 ± 0.059 [0.604, 0.676] | n/a | 14.17 ± 2.77 [12.53, 15.93] |
| Dyna-Q from scratch on each test maze | 5,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.04 ± 0.07 [0.00, 0.09] |
| Dyna-Q from scratch on each test maze | 10,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.04 ± 0.07 [0.00, 0.09] |
| Dyna-Q from scratch on each test maze | 20,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.04 ± 0.07 [0.00, 0.09] |
| Dyna-Q from scratch on each test maze | 50,000 | 1.000 ± 0.000 [1.000, 1.000] | 1.000 ± 0.000 [1.000, 1.000] | n/a | 0.04 ± 0.07 [0.00, 0.09] |

Generalisation gap (DQN, same metric on up to 50 of its own training mazes vs the unseen test mazes):

| Method | N training mazes | Success on training mazes | Success on unseen mazes |
|---|---|---|---|
| DQN | 10 | 0.810 ± 0.151 [0.710, 0.900] | 0.000 ± 0.000 [0.000, 0.000] |
| DQN | 100 | 0.054 ± 0.047 [0.028, 0.084] | 0.000 ± 0.000 [0.000, 0.000] |
| DQN | 1000 | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] |

![E5](e5/fig_generalisation.png)