"""
Offline trainer: SARSA (On-Policy TD Control) for OBELIX
Saves q_table every 50 episodes inside weights_sarsa/

SARSA update rule:
    td_target = r  (if terminal)
    td_target = r + gamma * Q[s', a']  (if not terminal)
    td_error  = td_target - Q[s, a]
    Q[s, a]  += alpha * td_error
"""

import argparse
import numpy as np
import random
import os
from collections import defaultdict
from tqdm import tqdm

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]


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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--obelix_py",      type=str,   required=True)
    parser.add_argument("--episodes",       type=int,   default=3000)
    parser.add_argument("--max_steps",      type=int,   default=1000)

    parser.add_argument("--gamma",          type=float, default=0.99)
    parser.add_argument("--alpha",          type=float, default=0.5)
    parser.add_argument("--alpha_min",      type=float, default=0.01)
    parser.add_argument("--alpha_decay",    type=float, default=0.001)
    parser.add_argument("--epsilon",        type=float, default=1.0)
    parser.add_argument("--epsilon_min",    type=float, default=0.05)
    parser.add_argument("--epsilon_decay",  type=float, default=0.001)

    parser.add_argument("--scaling_factor", type=int,   default=5)
    parser.add_argument("--difficulty",     type=int,   default=0)
    parser.add_argument("--wall_obstacles", action="store_true")

    parser.add_argument("--seed",           type=int,   default=0)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs("weights_sarsa", exist_ok=True)

    OBELIX = import_obelix(args.obelix_py)

    Q = defaultdict(lambda: np.zeros(len(ACTIONS)))

    for e in tqdm(range(args.episodes), desc="Training Episodes"):

        alpha   = decay_learning_rate(e, alpha_start=args.alpha,
                                      alpha_min=args.alpha_min, decay=args.alpha_decay)
        epsilon = decay_epsilon(e, eps_start=args.epsilon,
                                eps_min=args.epsilon_min, decay=args.epsilon_decay)

        env = OBELIX(
            scaling_factor=args.scaling_factor,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            wall_obstacles=args.wall_obstacles,
            seed=args.seed + e,
        )

        s, done = discretize_state(env.reset()), False

        a = action_select(Q, s, epsilon)

        while not done:

            s_prime_raw, r, done = env.step(ACTIONS[a], render=False)
            s_prime = discretize_state(s_prime_raw)

            a_prime = action_select(Q, s_prime, epsilon)

            td_target = r
            if not done:
                td_target = td_target + args.gamma * Q[s_prime][a_prime]

            td_error = td_target - Q[s][a]
            Q[s][a] += alpha * td_error

            s = s_prime
            a = a_prime

        if (e + 1) % 50 == 0:

            checkpoint_path = f"weights_sarsa/q_table_ep{e+1}.npy"
            np.save(checkpoint_path, dict(Q))

            print(
                f"Episode {e+1}/{args.episodes} | "
                f"α={alpha:.4f}  ε={epsilon:.4f} | "
                f"states learned={len(Q)} | saved {checkpoint_path}"
            )

    final_path = "weights_sarsa/q_table.npy"
    np.save(final_path, dict(Q))

    print("Training finished")
    print("States learned:", len(Q))
    print("Saved final:", final_path)


if __name__ == "__main__":
    main()