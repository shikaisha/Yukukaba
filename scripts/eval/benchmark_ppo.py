"""
scripts/eval/benchmark_ppo.py — PPO ベンチマーク (PPO×3 / PPO×1+Heuristic×2)
"""
import argparse
import json
import statistics
import time

import numpy as np
import onnxruntime as ort

from yukukaba.env import env
from yukukaba.utils.viz import progress_bar


def run_benchmark(label: str, num_games: int, seed: int, mode: str = "ppo_vs_heuristic",
                  model_path: str = "ppo_actor.onnx"):
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    all_scores = {i: [] for i in range(3)}
    win_count = [0, 0, 0]

    print(f"\n=== {label} ({num_games} games) ===")
    t0 = time.time()

    for game_idx in range(num_games):
        progress_bar(game_idx + 1, num_games)
        test_env = env()
        obs, _ = test_env.reset(seed=seed + game_idx)

        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                if mode == "ppo_only" or player_idx == 0:
                    obs_vec = obs[agent]["observation"].astype(np.float32)
                    mask = obs[agent]["action_mask"]
                    logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                    actions[agent] = int(np.argmax(np.where(mask == 1, logits, -1e9)))
                else:
                    actions[agent] = test_env.unwrapped._env.get_heuristic_action(player_idx)
            obs, _, _, _, _ = test_env.step(actions)

        state = json.loads(test_env.unwrapped._env.get_state_json())
        scores = {p["player_id"]: p["total_score"] for p in state["players"]}
        for pid, sc in scores.items():
            all_scores[pid].append(sc)
        win_count[max(scores, key=scores.get)] += 1

    elapsed = time.time() - t0
    print(f"\n  Time: {elapsed:.1f}s ({elapsed/num_games:.2f}s/game)\n")
    labels = ["PPO-0", "PPO-1", "PPO-2"] if mode == "ppo_only" else ["PPO", "Heur-1", "Heur-2"]
    for pid in range(3):
        s = all_scores[pid]
        print(
            f"  {labels[pid]:>10} | Win {win_count[pid]:>3}/{num_games}"
            f" ({win_count[pid]/num_games*100:>5.1f}%) |"
            f" Mean {statistics.mean(s):>6.1f} | Med {statistics.median(s):>6.1f}"
            f" | Min {min(s):>4} | Max {max(s):>4}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ppo_actor.onnx")
    parser.add_argument("--num-games", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_benchmark("PPO × 3", args.num_games, args.seed, "ppo_only", args.model)
    run_benchmark("PPO vs Heuristic × 2", args.num_games, args.seed, "ppo_vs_heuristic", args.model)


if __name__ == "__main__":
    main()
