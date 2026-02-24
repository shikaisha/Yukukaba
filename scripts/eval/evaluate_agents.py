"""
scripts/eval/evaluate_agents.py — PPO vs Heuristic 評価（thin wrapper）
"""
import argparse
import time
import statistics

import numpy as np
import onnxruntime as ort

from yukukaba.env import env
from yukukaba.utils.viz import print_score_stats, progress_bar


def evaluate_agents(model_path: str = "ppo_actor.onnx", num_games: int = 1000, seed: int = 42):
    print(f"Evaluating PPO ({model_path}) vs Heuristic (2 players) | {num_games} games")

    test_env = env()
    try:
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
    except Exception as e:
        print(f"Failed to load ONNX model: {e}")
        return

    wins = {"ppo": 0, "heuristic": 0, "draw": 0}
    scores = {"ppo": [], "heuristic": []}

    start_time = time.time()

    for game_idx in range(num_games):
        progress_bar(game_idx + 1, num_games)
        obs, _ = test_env.reset(seed=seed + game_idx)

        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                if player_idx == 0:
                    obs_vec = obs[agent]["observation"].astype(np.float32)
                    mask = obs[agent]["action_mask"]
                    logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                    actions[agent] = int(np.argmax(np.where(mask == 1, logits, -1e9)))
                else:
                    actions[agent] = test_env.unwrapped._env.get_heuristic_action(player_idx)
            obs, _, terminations, _, _ = test_env.step(actions)

        final_scores = test_env.unwrapped._env.get_scores()
        scores["ppo"].append(final_scores[0])
        scores["heuristic"].extend([final_scores[1], final_scores[2]])

        max_s = max(final_scores)
        winners = [i for i, s in enumerate(final_scores) if s == max_s]
        if len(winners) > 1:
            wins["draw"] += 1
        elif 0 in winners:
            wins["ppo"] += 1
        else:
            wins["heuristic"] += 1

    print()
    elapsed = time.time() - start_time
    print(f"\n--- Evaluation ({num_games} games, {elapsed:.2f}s) ---")
    print(f"  PPO wins:       {wins['ppo']:>4d} ({wins['ppo']/num_games*100:5.1f}%)")
    print(f"  Heuristic wins: {wins['heuristic']:>4d} ({wins['heuristic']/num_games*100:5.1f}%)")
    print(f"  Draws:          {wins['draw']:>4d} ({wins['draw']/num_games*100:5.1f}%)")
    print()
    print_score_stats("PPO       ", scores["ppo"])
    print_score_stats("Heuristic ", scores["heuristic"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ppo_actor.onnx")
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate_agents(args.model, args.num_games, args.seed)


if __name__ == "__main__":
    main()
