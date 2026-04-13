"""
Offline trainer: Dyna-Q for OBELIX
Saves q_table every 50 episodes inside weights_dynaq/

Dyna-Q combines:
  - Direct RL update (Q-learning on real experience)
  - Model learning  (T[s,a,s'] counts, R[s,a,s'] running mean)
  - Planning        (noPlanning simulated updates per real step)
"""

import argparse
import numpy as np
import random
import os
from collections import defaultdict
from tqdm import tqdm

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


def discretize_state(state):
    return tuple(np.round(state, 1))


def decay_learning_rate(episode: int, alpha_start: float = 0.5,
                        alpha_min: float = 0.01, decay: float = 0.001) -> float:
    return max(alpha_min, alpha_start * np.exp(-decay * episode))


def decay_epsilon(episode: int, eps_start: float = 1.0,
                  eps_min: float = 0.05, decay: float = 0.001) -> float:
    return max(eps_min, eps_start * np.exp(-decay * episode))


def action_select(Q, state, epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randint(0, len(ACTIONS) - 1)
    return int(np.argmax(Q[state]))


def get_visited_states_and_actions_taken(T: dict):
    """
    Return lists of visited states and actions taken from the T model.
    Mirrors: s_visited, a_taken = getVisitedStatesAndActionsTaken(T)
    """
    s_visited = []
    a_taken   = []
    for (s, a) in T:
        s_visited.append(s)
        a_taken.append(a)
    return s_visited, a_taken


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--obelix_py",      type=str,   required=True)
    parser.add_argument("--episodes",       type=int,   default=3000)
    parser.add_argument("--max_steps",      type=int,   default=3000)

    parser.add_argument("--gamma",          type=float, default=0.99)
    parser.add_argument("--alpha",          type=float, default=0.5)
    parser.add_argument("--alpha_min",      type=float, default=0.01)
    parser.add_argument("--alpha_decay",    type=float, default=0.001)
    parser.add_argument("--epsilon",        type=float, default=0.8)
    parser.add_argument("--epsilon_min",    type=float, default=0.05)
    parser.add_argument("--epsilon_decay",  type=float, default=0.008)
    parser.add_argument("--no_planning",    type=int,   default=5,
                        help="Number of planning (simulated) steps per real step")

    parser.add_argument("--scaling_factor", type=int,   default=5)
    parser.add_argument("--difficulty",     type=int,   default=0)
    parser.add_argument("--wall_obstacles", action="store_true")

    parser.add_argument("--seed",           type=int,   default=0)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs("weights_dynaq", exist_ok=True)

    OBELIX = import_obelix(args.obelix_py)

    # Q-table
    Q = defaultdict(lambda: np.zeros(len(ACTIONS)))

    # Model: T[s,a] is a dict {s': count}, R[s,a] is a dict {s': avg_reward}
    T = defaultdict(lambda: defaultdict(float))   # T[(s,a)][s'] = count
    R = defaultdict(lambda: defaultdict(float))   # R[(s,a)][s'] = avg reward

    # All states seen (needed to build the full S+ set for planning)
    all_states = set()

    best_reward    = -float("inf")   # best episode total reward seen so far
    best_ep        = -1

    for e in tqdm(range(args.episodes), desc="Training Episodes"):

        # -- decay schedules -------------------------------------------------
        alpha   = decay_learning_rate(e, alpha_start=args.alpha,
                                      alpha_min=args.alpha_min,
                                      decay=args.alpha_decay)
        epsilon = decay_epsilon(e, eps_start=args.epsilon,
                                eps_min=args.epsilon_min,
                                decay=args.epsilon_decay)

        env = OBELIX(
            scaling_factor=args.scaling_factor,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            wall_obstacles=args.wall_obstacles,
            seed=args.seed + e,
        )

        s, done = discretize_state(env.reset()), False
        all_states.add(s)

        episode_reward = 0.0

        while not done:

            # ---- (1) Real environment interaction --------------------------
            a = action_select(Q, s, epsilon)

            s_prime_raw, r, done = env.step(ACTIONS[a], render=False)
            s_prime = discretize_state(s_prime_raw)
            all_states.add(s_prime)
            episode_reward += r

            # ---- (2) Model update ------------------------------------------
            # T[s,a,s'] += 1
            T[(s, a)][s_prime] += 1

            # rDiff = r - R[s,a,s']
            # R[s,a,s'] += rDiff / T[s,a,s']   (running mean)
            r_diff = r - R[(s, a)][s_prime]
            R[(s, a)][s_prime] += r_diff / T[(s, a)][s_prime]

            # ---- (3) Direct RL update (Q-learning) -------------------------
            td_target = r
            if not done:
                td_target = td_target + args.gamma * float(np.max(Q[s_prime]))

            td_error = td_target - Q[s][a]
            Q[s][a] += alpha * td_error

            s_backup = s_prime   # save s' before planning loop overwrites s

            # ---- (4) Planning loop -----------------------------------------
            for _ in range(args.no_planning):

                # Skip if Q is all zeros (nothing learned yet)
                if sum(np.sum(v) for v in Q.values()) == 0:
                    break

                # Sample a previously visited (s, a) pair
                s_visited, a_taken = get_visited_states_and_actions_taken(T)

                s_sim = random.choice(s_visited)
                a_sim = random.choice(a_taken)

                # Make sure this (s_sim, a_sim) pair was actually seen
                if (s_sim, a_sim) not in T:
                    continue

                # Sample s' from model using transition probabilities
                t_counts = T[(s_sim, a_sim)]
                states_list = list(t_counts.keys())
                counts      = np.array([t_counts[x] for x in states_list], dtype=float)
                prob_s_prime = counts / counts.sum()

                s_prime_sim = states_list[
                    np.random.choice(len(states_list), p=prob_s_prime)
                ]

                r_sim = R[(s_sim, a_sim)][s_prime_sim]

                # Simulated Q-learning update (terminal not tracked in model,
                # so we always bootstrap)
                td_target_sim = r_sim + args.gamma * float(np.max(Q[s_prime_sim]))
                td_error_sim  = td_target_sim - Q[s_sim][a_sim]
                Q[s_sim][a_sim] += alpha * td_error_sim

            # Restore s to s' from real step (s = s_backUp)
            s = s_backup

        # -- best model save -------------------------------------------------
        if episode_reward > best_reward:
            best_reward = episode_reward
            best_ep     = e + 1
            best_path   = "weights_dynaq/q_table_best.npy"
            np.save(best_path, dict(Q))
            print(
                f"\n★ New best at episode {best_ep} | "
                f"reward={best_reward:.2f} | saved → {best_path}"
            )

        # -- checkpoint every 50 episodes ------------------------------------
        if (e + 1) % 50 == 0:
            checkpoint_path = f"weights_dynaq/q_table_ep{e+1}.npy"
            np.save(checkpoint_path, dict(Q))

            print(
                f"Episode {e+1}/{args.episodes} | "
                f"α={alpha:.4f}  ε={epsilon:.4f} | "
                f"reward={episode_reward:.2f}  best={best_reward:.2f} (ep {best_ep}) | "
                f"states learned={len(Q)} | saved {checkpoint_path}"
            )

    # -- final save ----------------------------------------------------------
    final_path = "weights_dynaq/q_table.npy"
    np.save(final_path, dict(Q))

    print("Training finished")
    print("States learned:", len(Q))
    print("Saved final:", final_path)
    print(f"Best model   : weights_dynaq/q_table_best.npy  (episode {best_ep}, reward={best_reward:.2f})")


if __name__ == "__main__":
    main()