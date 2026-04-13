"""
Offline trainer: First-Visit Monte Carlo Control for OBELIX
Saves q_table every 50 episodes inside weights_fv_mc/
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


def epsilon_greedy(Q, state, eps):

    if random.random() < eps:
        return random.randint(0, len(ACTIONS) - 1)

    return int(np.argmax(Q[state]))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--obelix_py", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--max_steps", type=int, default=1000)

    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=0.1)

    parser.add_argument("--scaling_factor", type=int, default=5)
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--wall_obstacles", action="store_true")

    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Create checkpoint folder
    os.makedirs("weights_fv_mc", exist_ok=True)

    OBELIX = import_obelix(args.obelix_py)

    Q = defaultdict(lambda: np.zeros(len(ACTIONS)))

    returns_sum = defaultdict(float)
    returns_count = defaultdict(float)

    for episode in tqdm(range(args.episodes), desc="Training Episodes"):

        env = OBELIX(
            scaling_factor=args.scaling_factor,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            wall_obstacles=args.wall_obstacles,
            seed=args.seed + episode,
        )

        state = discretize_state(env.reset())

        trajectory = []

        # Generate episode
        for step in range(args.max_steps):

            action = epsilon_greedy(Q, state, args.epsilon)

            next_state, reward, done = env.step(ACTIONS[action], render=False)

            next_state = discretize_state(next_state)

            trajectory.append((state, action, reward))

            state = next_state

            if done:
                break

        visited = set()
        G = 0

        # First-Visit MC update
        for t in reversed(range(len(trajectory))):

            s, a, r = trajectory[t]

            G = args.gamma * G + r

            if (s, a) not in visited:

                visited.add((s, a))

                returns_sum[(s, a)] += G
                returns_count[(s, a)] += 1

                Q[s][a] = returns_sum[(s, a)] / returns_count[(s, a)]

        # Save every 50 episodes
        if (episode + 1) % 50 == 0:

            checkpoint_path = f"weights_fv_mc/q_table_ep{episode+1}.npy"
            np.save(checkpoint_path, dict(Q))

            print(
                f"Episode {episode+1}/{args.episodes} | "
                f"states learned={len(Q)} | saved {checkpoint_path}"
            )

    # Final save
    final_path = "weights_fv_mc/q_table.npy"
    np.save(final_path, dict(Q))

    print("Training finished")
    print("States learned:", len(Q))
    print("Saved final:", final_path)


if __name__ == "__main__":
    main()