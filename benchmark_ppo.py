"""
ゆくカバくるカバ — PPOベンチマーク
PPO×3 / PPO×1+Heuristic×2 のスコア分布を計測
"""
import time
import json
import numpy as np
import onnxruntime as ort
import statistics

from env import env


def progress_bar(current, total, width=40):
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r  [{bar}] {current}/{total} ({pct*100:.0f}%)", end="", flush=True)


def run_benchmark(label, num_games, seed, mode="ppo_vs_heuristic"):
    """
    mode:
      "ppo_only"         -> PPO×3 (全員PPO)
      "ppo_vs_heuristic" -> P0=PPO, P1,P2=Heuristic
    """
    model_path = "ppo_actor.onnx"
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name

    all_scores = {i: [] for i in range(3)}
    win_count = [0, 0, 0]

    print(f"\n=== {label} ({num_games} games) ===")
    t0 = time.time()

    for game_idx in range(num_games):
        progress_bar(game_idx + 1, num_games)

        test_env = env()
        obs, info = test_env.reset(seed=seed + game_idx)

        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])

                if mode == "ppo_only" or player_idx == 0:
                    obs_vec = obs[agent]["observation"].astype(np.float32)
                    mask = obs[agent]["action_mask"]
                    logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                    valid_logits = np.where(mask == 1, logits, -1e9)
                    action = int(np.argmax(valid_logits))
                else:
                    action = test_env.unwrapped._env.get_heuristic_action(player_idx)

                actions[agent] = action

            obs, rewards, terminations, truncations, infos = test_env.step(actions)

        state = json.loads(test_env.unwrapped._env.get_state_json())

        scores = {}
        for p in state["players"]:
            pid = p["player_id"]
            score = p["total_score"]
            all_scores[pid].append(score)
            scores[pid] = score

        winner = max(scores, key=scores.get)
        win_count[winner] += 1

    elapsed = time.time() - t0
    print(f"\n  Time: {elapsed:.1f}s ({elapsed/num_games:.2f}s/game)\n")

    if mode == "ppo_only":
        labels = ["PPO-0", "PPO-1", "PPO-2"]
    else:
        labels = ["PPO", "Heur-1", "Heur-2"]

    for pid in range(3):
        s = all_scores[pid]
        lbl = labels[pid]
        print(
            f"  {lbl:>10} | Win {win_count[pid]:>3}/{num_games} "
            f"({win_count[pid]/num_games*100:>5.1f}%) | "
            f"Mean {statistics.mean(s):>6.1f} | "
            f"Med {statistics.median(s):>6.1f} | "
            f"Min {min(s):>4} | Max {max(s):>4}"
        )

    all_flat = []
    for pid in range(3):
        all_flat.extend(all_scores[pid])
    print(
        f"\n  {'Overall':>10} | "
        f"Mean {statistics.mean(all_flat):>6.1f} | "
        f"Med {statistics.median(all_flat):>6.1f} | "
        f"Stdev {statistics.stdev(all_flat):>5.1f} | "
        f"Min {min(all_flat):>4} | Max {max(all_flat):>4}"
    )


def main():
    SEED = 42

    run_benchmark(
        label="PPO × 3",
        num_games=50,
        seed=SEED,
        mode="ppo_only",
    )

    run_benchmark(
        label="PPO vs Heuristic × 2",
        num_games=50,
        seed=SEED,
        mode="ppo_vs_heuristic",
    )


if __name__ == "__main__":
    main()
