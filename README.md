# MazeBench

**Upload a maze. MazeBench validates it, computes the exact optimum, trains and evaluates several
reinforcement-learning agents over many seeds, and reports how close each one gets — with honest,
exactly computed metrics and confidence intervals.**

A robot is dropped into a maze it has never seen. It does not know the map. It has to find the shortest
safe route from the start to the goal by trying, failing and learning, with no one telling it the answer.
MazeBench measures how well, how fast and how reliably different RL algorithms manage that — against
the answer we *can* compute when we do know the map.

MazeBench grew out of a team lab project (tabular Q-learning vs SARSA on one 10x10 maze, see
[Credits](#credits)). The original script is kept unchanged in [`reference/maze_rl.py`](reference/maze_rl.py)
and MazeBench reproduces its results exactly (E1).

**Try it in your browser: [mazebench-alpha.vercel.app](https://mazebench-alpha.vercel.app)**. No install; the
benchmark's own Python runs in the page (seven tabular robots; the DQN robots need a local install, see
[Putting it online](#putting-it-online)).

---

## Framing: A* is the ground truth, RL is measured against it

On a known, deterministic map, A*/BFS gives the exact shortest path instantly. MazeBench therefore never
claims that RL "finds a better path than A*". It uses the exact solutions as ground truth:

| Ground truth | When | Used for |
|---|---|---|
| **BFS / A\*** | deterministic moves | shortest safe path (A* when cells have different costs) → *path gap* |
| **Value iteration / policy iteration** | any maze, including slip | optimal policy, optimal expected return, success and trap probability → *regret* |

RL is interesting where the exact methods need something RL does without:

1. **Stochastic mazes** (slip probability). The optimal policy is computed exactly by value iteration *from
   the model*; RL agents must approach it *without* the model (E3).
2. **Generalisation.** One trained network applied to mazes it has never seen, versus planning with the
   map (A*) or re-learning each maze from scratch (E5).
3. **Benchmarking learning itself**: sample efficiency, reliability across seeds and scaling with maze
   size, across algorithms (E2, E4).

---

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest                                    # 113 tests, ~15 s
```

```bash
mazebench validate examples/original.txt          # check a maze file
mazebench solve examples/cliff.json               # exact optimum only (A*/BFS + value iteration)
mazebench run --env examples/original.txt --algos all --seeds 10
mazebench generate --size 15 --seed 3             # random solvable maze (print, or --out file)
mazebench app                                     # web app on http://localhost:7860
mazebench site                                    # the same app as a static site (Python runs in the browser)
mazebench reproduce                               # every experiment + results/REPORT.md
```

`mazebench run` writes `results/runs/<maze>/`: `summary.csv` (ranked table), `per_seed.csv`, `curves.csv`,
`best_policy.json` / `.npz`, figures, and `section.md`.

---

## How to upload a maze

Three formats are accepted. Cells use five symbols:

| Symbol | Meaning |
|---|---|
| `S` | start (exactly one) |
| `G` | goal (one or more; ends the episode with a reward) |
| `T` | trap (any number; ends the episode with a penalty) |
| `#` | wall (cannot be entered; bumping into it costs a penalty and the agent stays put) |
| `.` | free cell |

**Text** (`.txt`): one row per line. Symbols may be separated by spaces. Blank lines and lines starting
with `;` are ignored.

```text
; my maze
S..#
.#.T
...G
```

**CSV** (`.csv`): one symbol per cell. `0` is accepted for `.` and `1` for `#`.

```text
S,.,.,#
.,1,.,T
0,0,0,G
```

**JSON** (`.json`): only `grid` is required. All other fields are optional and fall back to the defaults shown.

```json
{
  "name": "my_maze",
  "grid": ["S..#", ".#.T", "...G"],
  "rewards": {"goal": 100, "trap": -50, "step": -1, "wall": -5},
  "slip_prob": 0.1,
  "max_steps": 200,
  "gamma": 0.95,
  "goal_rewards": [{"cell": [2, 3], "reward": 100}],
  "trap_rewards": [{"cell": [1, 3], "reward": -50}],
  "costs": [[1, 1, 1, 1], [1, 1, 5, 1], [1, 1, 1, 1]]
}
```

| Field | Meaning |
|---|---|
| `grid` | list of row strings, list of lists of symbols, or one multi-line string |
| `rewards` | goal / trap / normal step / wall bump (defaults are the original project's) |
| `slip_prob` | with probability `1 - p` the intended move happens; otherwise one of the two perpendicular moves, each `p/2` |
| `max_steps` | episode time limit |
| `gamma` | discount factor, used by learning *and* by the exact optimum |
| `goal_rewards`, `trap_rewards` | per-cell overrides (e.g. a small near goal and a big far goal) |
| `costs` | cost of *entering* each cell; replaces `rewards.step`, and A* minimises total cost |

**Validation.** Every problem is reported at once, with positions:

- exactly one `S`, at least one `G`, only known symbols, rectangular grid, size from 2 cells up to 50x50;
- `slip_prob` in [0, 1), `gamma` in (0, 1), `max_steps` in [1, 100 000], finite rewards, `costs` the same
  shape as the grid and positive;
- **reachability**: if no goal can be reached, the message says whether walls enclose the start or whether
  every route crosses a trap (and which trap). A goal behind a trap is unreachable because traps end the episode.
- `max_steps` shorter than the shortest route is an error. Unreachable extra goals and odd rewards are warnings.

```text
$ mazebench validate examples/invalid/trap_blocked.txt
INVALID:
  - the goal is only reachable through a trap: the shortest route from S (0, 0) to G (2, 4) crosses
    trap(s) at (1, 2), and traps end the episode. Open a path around the trap(s) or move them.
```

More examples are in [`examples/`](examples) (valid ones) and [`examples/invalid/`](examples/invalid).

---

## Methods

**Environment.** [`mazebench/envs/gridmaze.py`](mazebench/envs/gridmaze.py) is a Gymnasium environment
(`reset`, `step`, `render`; registered as `MazeBench-v0`). Actions are Up/Down/Left/Right. Observations are
`index` (state number, for tabular agents), `grid` (4 one-hot planes — wall, agent, goal, trap — padded to a
fixed size so one network can play mazes of different sizes), or `window` (egocentric crop). The environment
samples from the same exact transition table ([`envs/model.py`](mazebench/envs/model.py)) that the
dynamic-programming baselines use, so the two cannot disagree.

**Exact baselines** ([`mazebench/baselines/`](mazebench/baselines)). BFS (unit costs) / A* (per-cell costs,
admissible Manhattan heuristic) for the shortest safe path. Value iteration and policy iteration for the
optimal policy (they agree to 1e-6 in the tests). `evaluate_policy` computes the *exact* expected discounted
return, success, trap and timeout probabilities and expected episode length of any policy under the episode
time limit, by pushing the state distribution forward for `max_steps` steps — no sampling.

**Agents** (common interface `agent.train(env, budget, seed) -> TrainResult` with policy and logs):

| Algorithm | Notes |
|---|---|
| Q-learning, SARSA | identical, bit for bit, to the original script under the original settings |
| Expected SARSA | expectation under the ε-greedy policy |
| Double Q-learning | two tables, random update side |
| Watkins' Q(λ), SARSA(λ) | replacing eligibility traces; Q(λ) cuts traces after exploratory actions |
| Dyna-Q | Q-learning + planning updates from a learned model that keeps observed outcomes per (s, a), so it also approximates slip |
| DQN, Double DQN (PyTorch) | experience replay, hard-updated target network, Huber loss, ε linear decay; MLP on the full-grid observation by default (`arch="cnn"` for a conv net on a GPU — on this CPU build of PyTorch a conv-net gradient step was ~100x slower than the MLP's) |

All tabular agents share one ε-greedy loop that draws random numbers in the same order as the original script.

**Hyper-parameter tuning** ([`eval/tuning.py`](mazebench/eval/tuning.py)). Optuna TPE per algorithm on a
**DEV set** of generated mazes (generator seeds 1000–1999). Test mazes come from disjoint seed ranges
([`configs/seeds.yaml`](configs/seeds.yaml)) and uploaded mazes are never tuned on. Trial 0 is always the
original lab hyper-parameters. Objective: mean greedy success probability over training checkpoints
(sample efficiency) minus final regret / (|J*| + 1).

**Evaluation** ([`eval/`](mazebench/eval)). Every result uses ≥ 10 seeds and reports mean, std and a 95%
percentile-bootstrap CI of the mean (10 000 resamples). The *greedy* policy is scored exactly from the model:

| Metric | Definition |
|---|---|
| success probability | P(reach a goal within `max_steps`) |
| path gap | greedy path length − A*/BFS shortest path (intended moves) |
| regret | J(value-iteration policy) − J(greedy policy), discounted, same time limit |
| env steps to 95% | first checkpoint after which greedy success stays ≥ 0.95 (with how many seeds got there) |
| trap probability | P(hit a trap within `max_steps`); also the fraction of training episodes ending in a trap |
| wall-clock | training time per run (runs execute in parallel worker processes, so this includes some contention) |

E1 additionally uses the original script's own metric definitions so its numbers are comparable.

**Experiments** (configs in [`configs/`](configs)):

| | Question |
|---|---|
| E1 | Does MazeBench reproduce the original report on the original maze? |
| E2 | On each maze, how do all algorithms rank? |
| E3 | With slip 0 / 0.1 / 0.2 / 0.3, do on-policy learners (SARSA, Expected SARSA) keep further from traps than Q-learning, and how does each compare with the exact optimal policy? |
| E4 | How does sample efficiency scale from 5x5 to 30x30? |
| E5 | Can one DQN trained on N random mazes solve unseen mazes, compared with A* and with retraining tabular agents per maze? |

---

## Results

All tables below are generated from the files in `results/` by `mazebench report` (full detail, figures and
per-seed CSVs in [`results/REPORT.md`](results/REPORT.md)). A cell that says **not run** was not run.

<!-- RESULTS:START -->
### E1 — reproduction of the original project

**27 of 27** numbers printed in the original report are reproduced (to the report's precision). Selected rows:

| Metric | Algorithm | Original report | MazeBench |
|---|---|---|---|
| BFS optimal path length (steps) | - | 22 | 22 |
| last-100 reward, mean over seeds | Q-learning | 78.5 | 78.5 |
| last-100 reward, std over seeds | Q-learning | 0.12 | 0.12 |
| last-100 success %, mean | Q-learning | 100.0 | 100.0 |
| episodes to converge, mean | Q-learning | 335 | 335 |
| seeds whose greedy path is optimal | Q-learning | 10 | 10 |
| last-100 reward, mean over seeds | SARSA | 78.1 | 78.1 |
| last-100 reward, std over seeds | SARSA | 0.89 | 0.89 |
| last-100 success %, mean | SARSA | 99.8 | 99.8 |
| episodes to converge, mean | SARSA | 337 | 337 |
| seeds whose greedy path is optimal | SARSA | 10 | 10 |

### E2 — per-maze benchmark

Each cell: exact greedy success probability (mean over seeds) · mean env steps until success stays ≥ 95% (seeds that got there / seeds). Per-maze tables with CIs, regret and path gap are in `results/REPORT.md`.

| Algorithm | `backtracker_15x15_d0.35_t3_s2000` | `cliff` | `mud_costs` | `multi_goal` | `original` | `original_slippery` | `prim_15x15_d0.35_t3_s2001` | `small` |
|---|---|---|---|---|---|---|---|---|
| Dyna-Q | 1.00 · 6.3k (10/10) **#1** | 1.00 · 1.2k (10/10) | 1.00 · 607 (10/10) | 1.00 · 1.2k (10/10) | 1.00 · 2.4k (10/10) **#1** | 0.95 · 60.0k (1/10) **#1** | 1.00 · 10.2k (10/10) | 1.00 · 608 (10/10) |
| Q(λ) | 1.00 · 15.3k (10/10) | 1.00 · 1.7k (10/10) | 1.00 · 678 (10/10) **#1** | 1.00 · 1.2k (10/10) | 1.00 · 6.1k (10/10) | 0.85 · never (0/10) | 1.00 · 18.6k (10/10) | 1.00 · 672 (10/10) **#1** |
| Q-learning | 1.00 · 20.7k (10/10) | 1.00 · 2.2k (10/10) | 1.00 · 737 (10/10) | 1.00 · 1.2k (10/10) | 1.00 · 7.1k (10/10) | 0.76 · never (0/10) | 1.00 · 25.2k (10/10) **#1** | 1.00 · 674 (10/10) |
| Expected SARSA | 1.00 · 32.4k (10/10) | 1.00 · 2.4k (10/10) | 1.00 · 1.1k (10/10) | 1.00 · 1.2k (10/10) | 1.00 · 10.0k (10/10) | 0.95 · never (0/10) | 0.99 · 35.7k (9/10) | 1.00 · 1.3k (10/10) |
| SARSA(λ) | 1.00 · 50.1k (10/10) | 1.00 · 3.5k (10/10) | 1.00 · 1.3k (10/10) | 1.00 · 1.2k (10/10) | 1.00 · 13.7k (10/10) | 0.95 · never (0/10) | 1.00 · 60.6k (10/10) | 1.00 · 1.8k (10/10) |
| Double Q | 1.00 · 65.7k (10/10) | 0.90 · 9.0k (9/10) | 1.00 · 1.8k (10/10) | 1.00 · 1.3k (10/10) | 1.00 · 19.2k (10/10) | 0.85 · never (0/10) | 1.00 · 81.3k (10/10) | 1.00 · 1.4k (10/10) |
| SARSA | 0.90 · 33.3k (9/10) | 1.00 · 2.5k (10/10) | 1.00 · 1.4k (10/10) | 1.00 · 1.2k (10/10) | 1.00 · 9.4k (10/10) | 0.95 · never (0/10) | 1.00 · 35.1k (10/10) | 1.00 · 1.1k (10/10) |
| Double DQN | 0.70 · 54.9k (7/10) | 1.00 · 7.3k (10/10) **#1** | 1.00 · 3.2k (10/10) | 1.00 · 3.8k (10/10) **#1** | 0.60 · 15.2k (6/10) | 0.85 · never (0/10) | 0.40 · 42.8k (4/10) | 1.00 · 3.4k (10/10) |
| DQN | 0.20 · 111.0k (2/10) | 1.00 · 13.2k (10/10) | 1.00 · 6.7k (10/10) | 1.00 · 9.4k (10/10) | 0.80 · 35.1k (8/10) | 0.76 · never (0/10) | 0.20 · 111.0k (2/10) | 1.00 · 9.0k (10/10) |

### E3 — stochasticity and traps

`cliff`: exact trap probability of the greedy policy / visitation-weighted distance to the nearest trap (mean over seeds). Optimal = value iteration on the true slippery MDP.

*tuned, decaying ε*

| slip | Optimal (VI) | Q-learning | SARSA | Expected SARSA |
|---|---|---|---|---|
| 0.0 | 0.000 / 1.18 | 0.000 / 1.40 | 0.000 / 2.05 | 0.000 / 2.08 |
| 0.1 | 0.057 / 2.21 | 0.029 / 1.82 | 0.045 / 2.12 | 0.055 / 2.18 |
| 0.2 | 0.111 / 2.26 | 0.011 / 1.89 | 0.022 / 1.91 | 0.012 / 2.01 |
| 0.3 | 0.000 / 2.02 | 0.000 / 2.07 | 0.018 / 2.18 | 0.000 / 2.19 |

*constant ε = 0.1*

| slip | Optimal (VI) | Q-learning | SARSA | Expected SARSA |
|---|---|---|---|---|
| 0.0 | 0.000 / 1.18 | 0.000 / 1.47 | 0.000 / 2.08 | 0.000 / 2.08 |
| 0.1 | 0.057 / 2.21 | 0.043 / 2.06 | 0.049 / 2.48 | 0.053 / 2.25 |
| 0.2 | 0.111 / 2.26 | 0.025 / 2.10 | 0.090 / 2.57 | 0.056 / 2.28 |
| 0.3 | 0.000 / 2.02 | 0.001 / 2.21 | 0.022 / 2.35 | 0.000 / 2.32 |

`original`: exact trap probability of the greedy policy / visitation-weighted distance to the nearest trap (mean over seeds). Optimal = value iteration on the true slippery MDP.

*tuned, decaying ε*

| slip | Optimal (VI) | Q-learning | SARSA | Expected SARSA |
|---|---|---|---|---|
| 0.0 | 0.000 / 8.14 | 0.000 / 8.14 | 0.000 / 8.50 | 0.000 / 8.21 |
| 0.1 | 0.053 / 8.85 | 0.042 / 9.63 | 0.053 / 8.61 | 0.053 / 8.62 |
| 0.2 | 0.111 / 8.84 | 0.089 / 9.35 | 0.100 / 8.51 | 0.111 / 8.64 |
| 0.3 | 0.176 / 8.83 | 0.035 / 7.35 | 0.071 / 8.06 | 0.124 / 8.43 |

*constant ε = 0.1*

| slip | Optimal (VI) | Q-learning | SARSA | Expected SARSA |
|---|---|---|---|---|
| 0.0 | 0.000 / 8.14 | 0.000 / 8.14 | 0.000 / 7.84 | 0.000 / 8.14 |
| 0.1 | 0.053 / 8.85 | 0.032 / 8.99 | 0.047 / 8.11 | 0.042 / 8.64 |
| 0.2 | 0.111 / 8.84 | 0.087 / 9.05 | 0.100 / 8.18 | 0.167 / 7.48 |
| 0.3 | 0.176 / 8.83 | 0.071 / 8.73 | 0.106 / 8.08 | 0.141 / 8.55 |

### E4 — scaling with maze size

Env steps until the greedy policy's exact success probability is >= 0.95 at every later checkpoint. 3 generated mazes per size x 10 seeds. Mean [95% bootstrap CI] over the runs that reached 95%, with how many did; runs that never reached it within the budget are counted in 'reached', not in the mean. DQN and Double DQN were only run up to 15x15 (`max_size_per_algo` in configs/e4.yaml), so larger sizes say not run.

| Size | Budget (env steps) | Q-learning | SARSA | Expected SARSA | Double Q | Q(λ) | SARSA(λ) | Dyna-Q | DQN | Double DQN |
|---|---|---|---|---|---|---|---|---|---|---|
| 5x5 | 20,000 | 1,817 [1,702, 1,932] (30/30) | 2,357 [2,225, 2,489] (30/30) | 2,364 [2,176, 2,564] (30/30) | 3,016 [2,784, 3,245] (30/30) | 1,615 [1,508, 1,718] (30/30) | 3,797 [3,689, 3,891] (30/30) | 703 [634, 769] (30/30) | 14,880 [14,493, 15,265] (27/30) | 5,253 [4,872, 5,694] (29/30) |
| 10x10 | 60,000 | 4,972 [4,377, 5,573] (30/30) | 7,331 [6,251, 8,490] (30/30) | 6,976 [6,141, 7,855] (30/30) | 15,141 [13,371, 17,081] (29/30) | 4,093 [3,612, 4,610] (30/30) | 9,728 [8,086, 11,489] (30/30) | 1,733 [1,532, 1,935] (30/30) | 20,198 [17,087, 24,506] (22/30) | 11,642 [9,029, 14,691] (22/30) |
| 15x15 | 150,000 | 24,916 [24,418, 25,416] (30/30) | 40,619 [39,418, 41,919] (30/30) | 36,120 [35,223, 36,922] (30/30) | 70,687 [68,834, 72,553] (29/30) | 20,522 [20,121, 20,920] (30/30) | 67,122 [64,324, 69,822] (30/30) | 7,443 [6,940, 7,948] (30/30) | 121,029 [102,027, 141,024] (3/30) | 64,413 [46,423, 83,565] (13/30) |
| 20x20 | 300,000 | 48,223 [46,025, 50,226] (30/30) | 78,029 [73,230, 82,630] (30/30) | 71,029 [66,821, 75,048] (30/30) | 138,651 [130,654, 146,258] (30/30) | 38,226 [35,828, 40,625] (30/30) | 135,229 [123,631, 146,639] (30/30) | 14,227 [13,031, 15,420] (30/30) | not run | not run |
| 25x25 | 500,000 | 96,695 [94,030, 99,030] (30/30) | 211,028 [176,365, 251,359] (30/30) | 150,370 [144,701, 155,708] (30/30) | 276,382 [268,721, 283,724] (30/30) | 75,702 [73,701, 77,701] (30/30) | 290,359 [278,028, 302,024] (30/30) | 29,028 [27,359, 30,695] (30/30) | not run | not run |
| 30x30 | 800,000 | 137,091 [134,422, 139,759] (30/30) | 252,175 [228,451, 285,281] (29/30) | 217,101 [213,362, 220,832] (30/30) | 398,994 [393,128, 404,332] (30/30) | 102,960 [100,290, 105,633] (30/30) | 405,896 [397,891, 413,367] (30/30) | 35,244 [32,586, 37,910] (30/30) | not run | not run |

### E5 — generalisation to unseen mazes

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
<!-- RESULTS:END -->

---

## Web app

`mazebench app` opens on http://127.0.0.1:7860 (`MAZEBENCH_LOCAL=1 mazebench app` lifts the demo limits;
`--host 0.0.0.0` serves other machines on your network). It is a small FastAPI server
([`mazebench/app/server.py`](mazebench/app/server.py)) with a JSON API over the same parsers, exact baselines and
`run_benchmark` used everywhere else, plus one static page ([`mazebench/app/static/`](mazebench/app/static/))
that draws the maze, charts and results in the browser. No metric is computed in the page.

Pick an example, make one with the generator, draw one by clicking or dragging across squares, upload a
.txt/.json/.csv file, or edit the source directly. The validator runs as you edit. Choose learners, tries
(seeds), practice time (env steps) and how slippery the floor is, then start. The job runs in the background
with a progress lane per learner. The board shows the A* shortest path against each learner's greedy path,
the moves (policy) of the perfect player or any learner, value heat maps, and a replay of one episode. Below
it: a plain-language summary, the ranked leaderboard, success and regret curves with 95% bootstrap bands,
learned vs. optimal value maps, and downloads of the report (zip with CSVs and figures) and the best policy
(JSON). The **Detailed** switch adds the technical names, confidence intervals, regret, trap risk, a per-cell
readout and the run log. Light and dark themes; works on a phone. Fonts load from Google Fonts when online
and fall back to system fonts otherwise.

Public-demo caps are in [`configs/demo_limits.yaml`](configs/demo_limits.yaml): maze size, seeds, env steps
per run and per job, a bounded job queue, one job at a time, and tighter caps for DQN.

### Putting it online

There are two ways, depending on whether the robots should train on a server or in the visitor's browser.

**Free, with no server: the static build.** `mazebench site` writes `site/`, the same page with the same
Python running in the visitor's browser ([Pyodide](https://pyodide.org), in web workers; see
[`browser.py`](mazebench/app/browser.py) and [`local.js`](mazebench/app/static/local.js)). Any static host can
serve it: Vercel, GitHub Pages, Netlify, a Hugging Face Static Space.

```bash
mazebench site
```

```bash
npx vercel deploy site --prod
```

The live site ([mazebench-alpha.vercel.app](https://mazebench-alpha.vercel.app)) also redeploys on every push to
`main`: [`vercel.json`](vercel.json) tells Vercel to run `python3 -m mazebench.app.site site`, which needs only
the standard library (the gymnasium wheels are kept in [`vendor/wheels/`](vendor/wheels/)).

What changes against the server version: DQN and Double DQN are left out (PyTorch does not run in a
browser); the first visit downloads about 30 MB (Pyodide, numpy, pandas, matplotlib, from the jsDelivr
CDN), cached after that; training runs on the visitor's device in up to four workers, and stops if the tab
closes. The numbers come from the same code: on the two examples compared (original and icy original), rankings,
success and trap probabilities matched a native run exactly, and regret agreed to about 12 significant digits
(WebAssembly floating point).
`tests/test_browser.py` checks the browser module against `run_benchmark`. To try the build locally:
`python -m http.server 8765 --directory site`.

**With a server: Docker.** The [`Dockerfile`](Dockerfile) runs the full app (all nine robots, the server's CPU)
anywhere that runs a container (Render, Railway, Fly.io, Hugging Face Docker Spaces, which need a paid plan
for new accounts), with the demo caps on and CPU-only PyTorch. The server keeps jobs in memory while the
page polls for them, so serverless hosts such as Vercel can't run this version.

```bash
docker build -t mazebench .
docker run -p 7860:7860 mazebench          # http://localhost:7860 ; add -e MAZEBENCH_LOCAL=1 to lift the caps
```

Both builds include `results/tuning/best_params.yaml` when it exists, so the "tuned settings" option works
only if tuning has been run; without it each robot uses its default settings.

---

## Reproduction

```bash
mazebench reproduce                 # E1, tuning, E2, E3, E4, E5, then results/REPORT.md
mazebench reproduce e1 e3           # a subset
mazebench report                    # rebuild REPORT.md (and the README results block) from results/
```

Everything is seeded: agent RNG, environment slip RNG (derived separately from the seed), maze generator,
Optuna sampler and bootstrap. Each experiment folder has a `meta.json` with the git commit, library versions
and the exact config. [`notebooks/dqn_colab.ipynb`](notebooks/dqn_colab.ipynb) runs the DQN tuning and E5 on Colab.

---

## Limitations

- **The model is known to the evaluator.** Exact scoring needs the transition model; MazeBench uses it only to
  *evaluate*, never to train the model-free agents. Dyna-Q learns its own model from experience.
- **Value iteration solves the infinite-horizon discounted problem**, while episodes stop at `max_steps`. Both
  the optimal and the learned policies are evaluated under the same time limit, so regret compares like with
  like, but the VI policy is not guaranteed optimal for the truncated problem (the difference is about
  γ^max_steps, e.g. 3.5e-5 for γ = 0.95 and 200 steps).
- **A\* and VI optimise different things** when cells have different costs or goals different rewards: A*
  minimises undiscounted path cost to the nearest goal, while VI maximises discounted return. Both are reported.
- **Small, discrete, fully observable grids.** No continuous control, partial observability (except the
  window observation), moving obstacles or real robots.
- **Hyper-parameters are tuned on a small DEV set** with a fixed budget. Results on very different mazes may
  improve with retuning. DQN got fewer tuning trials than the tabular agents because it costs ~150x more per step.
- **Wall-clock times** come from parallel worker processes on one laptop and include contention. Compare them
  within a table, not across machines.
- **DQN uses an MLP by default** because CPU convolutions were slow on the development machine. A conv net
  (`arch: cnn`) may generalise differently. That configuration was not part of the reported runs.

---

## Project layout

```text
mazebench/
  spec.py, grid.py      maze description and helpers
  parsers/              text / JSON / CSV parsers and the validator
  envs/                 exact model, Gymnasium env, maze generator
  baselines/            BFS / A*, value and policy iteration, exact policy evaluation
  agents/               tabular agents, Dyna-Q, DQN / Double DQN
  eval/                 metrics, bootstrap stats, benchmark runner, tuning, report builder
  experiments/          E1–E5, tuning, run_all
  viz/                  figures
  app/                  web app: FastAPI JSON API, static page, background jobs
  cli.py
configs/  examples/  notebooks/  reference/  results/  tests/
```

## Credits

MazeBench began as the RL Lab CA mini project *"Autonomous Maze Solving using Tabular Q-Learning (with SARSA
Comparison)"*, Department of Computer Engineering, K. J. Somaiya School of Engineering, by Rohan Suri,
Rushil Kushari, Saad Waghoo and Sahil Kanchan. The original script is preserved in `reference/maze_rl.py`.

References: Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018); Watkins & Dayan,
"Q-learning" (1992); Rummery & Niranjan (1994); van Hasselt, "Double Q-learning" (2010); Mnih et al.,
"Human-level control through deep reinforcement learning" (2015); van Hasselt, Guez & Silver, "Deep
Reinforcement Learning with Double Q-learning" (2016); Akiba et al., "Optuna" (2019); Gymnasium.
