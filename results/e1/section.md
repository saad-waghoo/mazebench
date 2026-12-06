27 of 27 numbers printed in the original report are reproduced (to the report's precision).

| Metric | Algorithm | Reported | Reproduced | Match |
|---|---|---|---|---|
| BFS optimal path length (steps) | - | 22 | 22 | yes |
| seed 0: first100_reward | Q-learning | -364.9 | -364.9 | yes |
| seed 0: last100_reward | Q-learning | 78.4 | 78.4 | yes |
| seed 0: first100_success_pct | Q-learning | 24.0 | 24.0 | yes |
| seed 0: last100_success_pct | Q-learning | 100.0 | 100.0 | yes |
| seed 0: first100_steps | Q-learning | 145.7 | 145.7 | yes |
| seed 0: last100_steps | Q-learning | 22.3 | 22.25 (rounds to 22.3) | yes |
| seed 0: converge_episode | Q-learning | 290 | 290 | yes |
| seed 0: greedy_steps | Q-learning | 22 | 22 | yes |
| last-100 reward, mean over seeds | Q-learning | 78.5 | 78.5 | yes |
| last-100 reward, std over seeds | Q-learning | 0.12 | 0.12 | yes |
| last-100 success %, mean | Q-learning | 100.0 | 100.0 | yes |
| episodes to converge, mean | Q-learning | 335 | 335 | yes |
| episodes to converge, min | Q-learning | 271 | 271 | yes |
| episodes to converge, max | Q-learning | 476 | 476 | yes |
| episodes to converge, per seed | Q-learning | [290, 399, 287, 277, 382, 476, 356, 310, 271, 303] | [290, 399, 287, 277, 382, 476, 356, 310, 271, 303] | yes |
| seeds whose greedy policy reaches goal | Q-learning | 10 | 10 | yes |
| seeds whose greedy path is optimal | Q-learning | 10 | 10 | yes |
| last-100 reward, mean over seeds | SARSA | 78.1 | 78.1 | yes |
| last-100 reward, std over seeds | SARSA | 0.89 | 0.89 | yes |
| last-100 success %, mean | SARSA | 99.8 | 99.8 | yes |
| episodes to converge, mean | SARSA | 337 | 337 | yes |
| episodes to converge, min | SARSA | 267 | 267 | yes |
| episodes to converge, max | SARSA | 470 | 470 | yes |
| episodes to converge, per seed | SARSA | [267, 280, 325, 378, 335, 280, 327, 470, 411, 296] | [267, 280, 325, 378, 335, 280, 327, 470, 411, 296] | yes |
| seeds whose greedy policy reaches goal | SARSA | 10 | 10 | yes |
| seeds whose greedy path is optimal | SARSA | 10 | 10 | yes |

Extra MazeBench metrics on the same runs (mean ± std [95% bootstrap CI] over 10 seeds):

| Algorithm | Regret vs value-iteration optimum | Training time (s) |
|---|---|---|
| Q-learning | 0.000 ± 0.000 [0.000, 0.000] | 0.14 ± 0.00 [0.14, 0.14] |
| SARSA | 0.000 ± 0.000 [0.000, 0.000] | 0.13 ± 0.00 [0.13, 0.13] |

![E1 reward curves](e1/fig_reward_compare.png)