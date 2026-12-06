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
**not run** — run `mazebench reproduce`.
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
