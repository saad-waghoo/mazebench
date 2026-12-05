"""
Reinforcement Learning Lab CA - Mini Project
Title : Autonomous Maze Solving using Tabular Q-Learning (with SARSA comparison)

HOW TO RUN :  python maze_rl_simple.py
OUTPUT     :  console summary + graph images (fig_*.png) + results.txt

The code is divided into the same parts as the report:
    PART 1  Environment            (Report 2.4  RL formulation)
    PART 2  Agent: Q-learning/SARSA (Report 2.5, 3.3, 3.5)
    PART 3  Hyperparameters        (Report 3.4)
    PART 4  Training + evaluation  (Report 3.5, 3.6, 4.1, 4.2)
    PART 5  Graphs                 (Report 3.1, 3.6, 4.3)
    PART 6  Main program           (runs everything and prints results)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save images without opening a window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import deque


# =====================================================================
# PART 1 : ENVIRONMENT  (the maze)
# =====================================================================
# S = start, G = goal, T = trap, # = wall, . = free cell
MAZE = [
    "S.#.....#.",
    ".##.###.#.",
    "....#...#.",
    ".####.#...",
    "......#.#.",
    ".####.#.#.",
    ".#....#.#.",
    ".#.####.#.",
    ".#......T.",
    "...####.#G",
]

ROWS = len(MAZE)
COLS = len(MAZE[0])

# Four actions. Each is a (row change, column change)
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]       # 0=Up 1=Down 2=Left 3=Right
ACTION_NAMES = ["Up", "Down", "Left", "Right"]

# Rewards (Report 2.4)
REWARD_GOAL = 100      # reaching the goal
REWARD_TRAP = -50      # stepping on the trap (episode ends)
REWARD_STEP = -1       # every normal move (so the agent prefers short paths)
REWARD_WALL = -5       # hitting a wall / boundary (agent stays in same cell)

MAX_STEPS = 200        # an episode stops after 200 steps (timeout)

# Read the maze text and note where the walls, start, goal and trap are
WALLS = []
TRAPS = []
START = None
GOAL = None
for r in range(ROWS):
    for c in range(COLS):
        cell = MAZE[r][c]
        if cell == "#":
            WALLS.append((r, c))
        elif cell == "T":
            TRAPS.append((r, c))
        elif cell == "S":
            START = (r, c)
        elif cell == "G":
            GOAL = (r, c)


def step(state, action):
    """
    The environment: agent is in `state` and takes `action`.
    Returns (next_state, reward, done)
    """
    row, col = state
    d_row, d_col = ACTIONS[action]
    new_row = row + d_row
    new_col = col + d_col

    # Case 1: outside the grid or inside a wall -> stay in place, penalty
    outside = new_row < 0 or new_row >= ROWS or new_col < 0 or new_col >= COLS
    if outside or (new_row, new_col) in WALLS:
        return state, REWARD_WALL, False

    next_state = (new_row, new_col)

    # Case 2: reached the goal -> big reward, episode ends
    if next_state == GOAL:
        return next_state, REWARD_GOAL, True

    # Case 3: fell into the trap -> penalty, episode ends
    if next_state in TRAPS:
        return next_state, REWARD_TRAP, True

    # Case 4: normal move
    return next_state, REWARD_STEP, False


def shortest_path_length():
    """
    BFS (Breadth First Search) finds the TRUE shortest path length.
    We use it only to CHECK our agent. The agent itself never sees it.
    """
    queue = deque()
    queue.append((START, 0))
    visited = [START]
    while len(queue) > 0:
        state, dist = queue.popleft()
        if state == GOAL:
            return dist
        for action in range(4):
            next_state, reward, done = step(state, action)
            if next_state not in visited and next_state not in TRAPS:
                visited.append(next_state)
                queue.append((next_state, dist + 1))
    return None


OPTIMAL_STEPS = shortest_path_length()    # = 22 for this maze


# =====================================================================
# PART 2 : AGENT  (Q-learning and SARSA)
# =====================================================================
# Q-table: Q[row][col][action] = how good is this action in this cell?
# It starts as all zeros (agent knows nothing).

def choose_action(Q, state, epsilon, rng):
    """
    Epsilon-greedy:
      with probability epsilon -> EXPLORE (random action)
      otherwise                -> EXPLOIT (action with the highest Q value)
    """
    if rng.random() < epsilon:
        return int(rng.integers(4))

    q_values = Q[state]                      # 4 numbers for this cell
    best_value = q_values.max()
    best_actions = []                        # if there is a tie, pick randomly
    for a in range(4):
        if q_values[a] == best_value:
            best_actions.append(a)
    return int(rng.choice(best_actions))


def train(algorithm, episodes, alpha, gamma, eps_start, eps_min, eps_decay, seed):
    """
    Trains the agent. algorithm = "q" (Q-learning) or "sarsa".
    Returns the learned Q-table and the logs of every episode.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))
    epsilon = eps_start

    rewards_log = []       # total reward of each episode
    steps_log = []         # number of steps in each episode
    success_log = []       # 1 if the goal was reached, else 0
    epsilon_log = []

    for episode in range(episodes):
        state = START
        action = choose_action(Q, state, epsilon, rng)
        total_reward = 0
        steps = 0
        done = False

        while not done and steps < MAX_STEPS:
            # 1. take the action, see what the environment gives back
            next_state, reward, done = step(state, action)
            steps += 1
            total_reward += reward

            # 2. choose the next action (needed for SARSA)
            next_action = choose_action(Q, next_state, epsilon, rng)

            # 3. compute the TD target
            if done:
                target = reward                          # no future after the end
            elif algorithm == "q":
                # Q-learning: use the BEST next action  (off-policy)
                target = reward + gamma * Q[next_state].max()
            else:
                # SARSA: use the action we will ACTUALLY take (on-policy)
                target = reward + gamma * Q[next_state][next_action]

            # 4. LEARN: move Q a small step (alpha) towards the target
            Q[state][action] = Q[state][action] + alpha * (target - Q[state][action])

            # 5. move on
            state = next_state
            action = next_action

        reached_goal = 1 if (done and state == GOAL) else 0
        rewards_log.append(total_reward)
        steps_log.append(steps)
        success_log.append(reached_goal)
        epsilon_log.append(epsilon)

        # explore less as the agent learns
        epsilon = max(eps_min, epsilon * eps_decay)

    return Q, np.array(rewards_log), np.array(steps_log), np.array(success_log), np.array(epsilon_log)


def greedy_path(Q):
    """Follow the learned policy (always the best action, no randomness)."""
    state = START
    path = [state]
    for i in range(MAX_STEPS):
        action = int(np.argmax(Q[state]))
        next_state, reward, done = step(state, action)
        if next_state == state:          # stuck against a wall -> stop
            break
        path.append(next_state)
        state = next_state
        if done:
            break
    return path


# =====================================================================
# PART 3 : HYPERPARAMETERS  (Report 3.4)
# =====================================================================
ALPHA = 0.1            # learning rate
GAMMA = 0.95           # discount factor
EPS_START = 1.0        # start fully random
EPS_MIN = 0.01         # never go below 1% exploration
EPS_DECAY = 0.995      # multiply epsilon by this after each episode
EPISODES = 1000
NUM_SEEDS = 10         # repeat the experiment 10 times for a fair comparison


# =====================================================================
# PART 4 : METRICS  (Report 4.2)
# =====================================================================
def moving_average(values, window):
    """Average of every `window` consecutive values (smooths noisy graphs)."""
    result = []
    for i in range(len(values) - window + 1):
        result.append(np.mean(values[i:i + window]))
    return np.array(result)


def convergence_episode(success_log):
    """
    First episode after which the 50-episode success rate stays >= 95%.
    """
    window = 50
    avg = moving_average(success_log, window)
    for i in range(len(avg)):
        if avg[i] >= 0.95 and np.all(avg[i:] >= 0.90):
            return i + window
    return None


# =====================================================================
# PART 5 : GRAPHS
# =====================================================================
def draw_maze(ax, Q=None, path=None, title=""):
    """Draws the maze. Optionally draws policy arrows and the agent's path."""
    for r in range(ROWS):
        for c in range(COLS):
            color = "white"
            if (r, c) in WALLS:
                color = "#2b2b2b"
            elif (r, c) == START:
                color = "#9ecae1"
            elif (r, c) == GOAL:
                color = "#a1d99b"
            elif (r, c) in TRAPS:
                color = "#fc9272"
            # y axis is flipped so row 0 appears at the top
            ax.add_patch(Rectangle((c, ROWS - 1 - r), 1, 1, fc=color, ec="#999999", lw=0.8))

    ax.text(START[1] + 0.5, ROWS - 1 - START[0] + 0.5, "S", ha="center", va="center", fontweight="bold")
    ax.text(GOAL[1] + 0.5, ROWS - 1 - GOAL[0] + 0.5, "G", ha="center", va="center", fontweight="bold")
    for t in TRAPS:
        ax.text(t[1] + 0.5, ROWS - 1 - t[0] + 0.5, "T", ha="center", va="center",
                fontweight="bold", color="#a50f15")

    # arrows showing the best action in each free cell
    if Q is not None:
        arrow = {0: (0, 0.28), 1: (0, -0.28), 2: (-0.28, 0), 3: (0.28, 0)}
        for r in range(ROWS):
            for c in range(COLS):
                special = (r, c) in WALLS or (r, c) in TRAPS or (r, c) == GOAL or (r, c) == START
                if special or Q[r, c].max() == 0:
                    continue
                best = int(np.argmax(Q[r, c]))
                dx, dy = arrow[best]
                ax.arrow(c + 0.5 - dx / 2, ROWS - 1 - r + 0.5 - dy / 2, dx, dy,
                         head_width=0.16, fc="#08519c", ec="#08519c", length_includes_head=True)

    # the route taken by the agent
    if path is not None:
        xs = []
        ys = []
        for p in path:
            xs.append(p[1] + 0.5)
            ys.append(ROWS - 1 - p[0] + 0.5)
        ax.plot(xs, ys, color="#e6550d", lw=3, alpha=0.85, marker="o", ms=4)

    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)


def draw_workflow(filename):
    """Block diagram of the RL loop (Report 3.1, Figure 1)."""
    fig, ax = plt.subplots(figsize=(10, 3))
    boxes = ["Environment\n(Maze)", "State\n(row, col)", "RL Agent\n(Q-table)",
             "Action\n(U/D/L/R)", "Reward\n(+100, -50,\n-1, -5)", "State Update\n(s = s')", "Learning\n(Q update)"]
    x = 0.2
    for i in range(len(boxes)):
        ax.add_patch(Rectangle((x, 0.8), 1.2, 1.0, fc="#deebf7", ec="#08519c", lw=1.5))
        ax.text(x + 0.6, 1.3, boxes[i], ha="center", va="center", fontsize=8)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + 1.55, 1.3), xytext=(x + 1.2, 1.3),
                        arrowprops=dict(arrowstyle="->", lw=1.5))
        x = x + 1.55
    # arrow from "Learning" back to the Agent to show the loop repeats
    ax.annotate("", xy=(3.65, 0.8), xytext=(x - 0.95, 0.8),
                arrowprops=dict(arrowstyle="->", lw=1.5, connectionstyle="arc3,rad=-0.35", color="#e6550d"))
    ax.text(6.5, -0.15, "repeat until goal / trap / 200 steps", ha="center", fontsize=9, color="#e6550d")
    ax.set_xlim(0, x)
    ax.set_ylim(-0.4, 2)
    ax.axis("off")
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()


def make_graphs(Q, rewards, steps, success, epsilons, runs_q, runs_sarsa, Q_stages):
    """Saves all the graphs used in the report."""
    plt.rcParams.update({"font.size": 10})
    n = len(rewards)

    # Fig 1 : workflow
    draw_workflow("fig_workflow.png")

    # Fig 2 : maze
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    draw_maze(ax, title="10x10 Maze Environment")
    fig.savefig("fig_maze.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 3 : learned policy + greedy path
    path = greedy_path(Q)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
    draw_maze(axs[0], Q, None, "Learned policy (Q-learning)")
    draw_maze(axs[1], Q, path, "Greedy path: " + str(len(path) - 1) + " steps")
    fig.savefig("fig_policy.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 4 : agent behaviour after 5, 150, 1000 episodes
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    titles = ["After 5 episodes", "After 150 episodes", "After 1000 episodes"]
    for i in range(3):
        draw_maze(axs[i], None, greedy_path(Q_stages[i]), titles[i])
    fig.savefig("fig_stages.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 5 : reward vs episode
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(rewards, color="#9ecae1", lw=0.6, label="Per-episode reward")
    ax.plot(range(24, n), moving_average(rewards, 25), color="#08519c", lw=2, label="Moving avg (25)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title("Q-learning: Reward vs Episode")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig("fig_reward.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 6 : success rate vs episode (Q-learning and SARSA)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(range(49, n), moving_average(success, 50) * 100, color="#238b45", lw=2, label="Q-learning")
    ax.plot(range(49, n), moving_average(runs_sarsa[0][3], 50) * 100, color="#e6550d", lw=2, label="SARSA")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (%) [50-ep window]")
    ax.set_title("Success Rate vs Episode (training, with exploration)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig("fig_success.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 7 : steps per episode
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(steps, color="#fdd0a2", lw=0.6)
    ax.plot(range(24, n), moving_average(steps, 25), color="#d94801", lw=2, label="Moving avg (25)")
    ax.axhline(OPTIMAL_STEPS, color="k", ls="--", lw=1, label="Optimal = " + str(OPTIMAL_STEPS) + " steps")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps per episode")
    ax.set_title("Q-learning: Steps per Episode vs Episode")
    ax.set_ylim(0, MAX_STEPS + 10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig("fig_steps.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 8 : Q-learning vs SARSA (average of 10 seeds)
    avg_q = np.mean([run[1] for run in runs_q], axis=0)
    avg_s = np.mean([run[1] for run in runs_sarsa], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(range(24, n), moving_average(avg_q, 25), color="#08519c", lw=2, label="Q-learning (mean of 10 seeds)")
    ax.plot(range(24, n), moving_average(avg_s, 25), color="#e6550d", lw=2, label="SARSA (mean of 10 seeds)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (moving avg 25)")
    ax.set_title("Q-learning vs SARSA")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.savefig("fig_compare.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 9 : value heatmap  V(s) = max Q(s, a)
    V = Q.max(axis=2).copy()
    for w in WALLS:
        V[w] = np.nan
    fig, ax = plt.subplots(figsize=(5, 4.4))
    img = ax.imshow(V, cmap="viridis")
    plt.colorbar(img, ax=ax, label="max_a Q(s,a)")
    ax.set_title("State-value heatmap V(s) = max Q")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    fig.savefig("fig_value.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 10 : epsilon decay
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(epsilons, color="#6a51a3", lw=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate Decay")
    ax.grid(alpha=0.3)
    fig.savefig("fig_eps.png", dpi=200, bbox_inches="tight")
    plt.close()


# =====================================================================
# PART 6 : MAIN PROGRAM
# =====================================================================
def main():
    print("Maze size:", ROWS, "x", COLS, "| walls:", len(WALLS), "| trap at:", TRAPS[0])
    print("Optimal path length (BFS):", OPTIMAL_STEPS, "steps")

    # ---- Train both algorithms on 10 different random seeds ----
    runs_q = []
    runs_sarsa = []
    for seed in range(NUM_SEEDS):
        runs_q.append(train("q", EPISODES, ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, seed))
        runs_sarsa.append(train("sarsa", EPISODES, ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, seed))
    print("Training finished: 2 algorithms x", NUM_SEEDS, "seeds x", EPISODES, "episodes")

    # The main run used for the main graphs is seed 0
    Q, rewards, steps, success, epsilons = runs_q[0]
    path = greedy_path(Q)

    # ---- Metrics for the main run (Report Table 1) ----
    print("\n===== Q-LEARNING (seed 0) =====")
    print("                        First 100 eps   Last 100 eps")
    print("Average reward        : %10.2f %14.2f" % (rewards[:100].mean(), rewards[-100:].mean()))
    print("Success rate (%%)      : %10.2f %14.2f" % (success[:100].mean() * 100, success[-100:].mean() * 100))
    print("Average steps         : %10.2f %14.2f" % (steps[:100].mean(), steps[-100:].mean()))
    print("Converged at episode  :", convergence_episode(success))
    print("Best episode reward   :", rewards.max(), "(max possible = 100 - 21 = 79)")
    print("Final epsilon         :", epsilons[-1])
    print("Greedy path length    :", len(path) - 1, "| reached goal:", path[-1] == GOAL)
    print("Learned route (row,col):", " -> ".join(str(p) for p in path))

    # ---- Comparison over 10 seeds (Report Table 2) ----
    def summarise(runs):
        last100_rewards = []      # one average per seed
        last100_success = []
        converge = []
        greedy_ok = 0
        greedy_optimal = 0
        for run in runs:
            last100_rewards.append(run[1][-100:].mean())
            last100_success.append(run[3][-100:].mean() * 100)
            converge.append(convergence_episode(run[3]))
            p = greedy_path(run[0])
            if p[-1] == GOAL:
                greedy_ok += 1
                if len(p) - 1 == OPTIMAL_STEPS:
                    greedy_optimal += 1
        return last100_rewards, last100_success, converge, greedy_ok, greedy_optimal

    q_rew, q_suc, q_conv, q_ok, q_opt = summarise(runs_q)
    s_rew, s_suc, s_conv, s_ok, s_opt = summarise(runs_sarsa)

    print("\n===== Q-LEARNING vs SARSA (mean of %d seeds) =====" % NUM_SEEDS)
    print("%-38s %-18s %-18s" % ("Metric", "Q-learning", "SARSA"))
    print("%-38s %-18s %-18s" % ("Avg reward, last 100 eps",
          "%.1f +/- %.2f" % (np.mean(q_rew), np.std(q_rew)),
          "%.1f +/- %.2f" % (np.mean(s_rew), np.std(s_rew))))
    print("%-38s %-18s %-18s" % ("Success rate, last 100 eps (%)",
          "%.1f" % np.mean(q_suc), "%.1f" % np.mean(s_suc)))
    print("%-38s %-18s %-18s" % ("Episodes to converge (mean)",
          "%.0f (%d-%d)" % (np.mean(q_conv), min(q_conv), max(q_conv)),
          "%.0f (%d-%d)" % (np.mean(s_conv), min(s_conv), max(s_conv))))
    print("%-38s %-18s %-18s" % ("Greedy policy reaches goal",
          str(q_ok) + " / " + str(NUM_SEEDS), str(s_ok) + " / " + str(NUM_SEEDS)))
    print("%-38s %-18s %-18s" % ("Greedy path optimal (22 steps)",
          str(q_opt) + " / " + str(NUM_SEEDS), str(s_opt) + " / " + str(NUM_SEEDS)))

    # ---- Graphs ----
    # agent after 5 and 150 episodes (to show learning progress)
    Q_5 = train("q", 5, ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, 0)[0]
    Q_150 = train("q", 150, ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, 0)[0]
    make_graphs(Q, rewards, steps, success, epsilons, runs_q, runs_sarsa, [Q_5, Q_150, Q])
    print("\nGraphs saved: fig_workflow, fig_maze, fig_policy, fig_stages, fig_reward,")
    print("              fig_success, fig_steps, fig_compare, fig_value, fig_eps (.png)")


if __name__ == "__main__":
    main()
