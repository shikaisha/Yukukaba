"""
scripts/collect_logs.py — ヒューリスティックログ収集スクリプト

collect_logs.py から移動（デッドコードは Phase 1-A で削除済み）。
"""
import argparse

from yukukaba.env import env
import numpy as np
import time


def collect_heuristic_logs_simple(num_games: int, save_path: str = "logs.npz"):
    print(f"Collecting {num_games} heuristic games...")
    start_time = time.time()

    test_env = env()
    obs, _ = test_env.reset(seed=42)

    all_obs: list[np.ndarray] = []
    all_actions: list[int] = []

    for _ in range(num_games):
        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                action = test_env.unwrapped._env.get_heuristic_action(player_idx)
                actions[agent] = action
                all_obs.append(obs[agent]["observation"])
                all_actions.append(action)
            obs, _, _, _, _ = test_env.step(actions)
        obs, _ = test_env.reset()

    all_obs_np     = np.array(all_obs,     dtype=np.float32)
    all_actions_np = np.array(all_actions, dtype=np.int64)
    np.savez_compressed(save_path, obs=all_obs_np, actions=all_actions_np)

    elapsed = time.time() - start_time
    n = len(all_obs_np)
    print(f"Saved {n} steps from {num_games} games to {save_path} ({elapsed:.2f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--save-path", type=str, default="logs.npz")
    args = parser.parse_args()
    collect_heuristic_logs_simple(args.num_games, args.save_path)


if __name__ == "__main__":
    main()
