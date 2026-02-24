import time
import os
import random
import numpy as np
from env import env


def collect_heuristic_logs_simple(num_games: int, save_path: str = "logs.npz"):
    print(f"Collecting {num_games} heuristic games...")
    start_time = time.time()
    
    test_env = env()
    
    all_obs = []
    all_actions = []
    
    for game_idx in range(num_games):
        obs, info = test_env.reset(seed=42 + game_idx)
        
        while test_env.agents:
            actions = {}
            # Before stepping, record the observation and get heuristic action
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                action = test_env.unwrapped._env.get_heuristic_action(player_idx)
                actions[agent] = action
                
                # Save purely the float vector for BC
                all_obs.append(obs[agent]["observation"])
                all_actions.append(action)
                
            obs, rewards, terminations, truncations, infos = test_env.step(actions)
            
        if (game_idx + 1) % 100 == 0:
            print(f"Completed {game_idx + 1}/{num_games} games...")
            
    print(f"Collection finished in {time.time() - start_time:.2f}s")
    
    all_obs_np = np.array(all_obs, dtype=np.float32)
    all_actions_np = np.array(all_actions, dtype=np.int32)
    
    print(f"Total steps collected: {len(all_obs_np)}")
    
    np.savez_compressed(save_path, obs=all_obs_np, actions=all_actions_np)
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    collect_heuristic_logs_simple(1000, "heuristic_logs.npz")
