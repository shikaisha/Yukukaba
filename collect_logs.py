import time
import os
import random
import numpy as np
from env import env

def collect_heuristic_logs(num_games: int, seed: int = 42, save_path: str = "logs.npz"):
    print(f"Collecting {num_games} heuristic games...")
    start_time = time.time()
    
    test_env = env()
    test_env.reset(seed=seed)
    random.seed(seed)
    
    all_observations = []
    all_actions = []
    all_returns = []
    
    # Simple arrays to keep track of games to assign final returns
    current_game_obs = [[] for _ in range(3)]
    current_game_actions = [[] for _ in range(3)]
    
    games_completed = 0
    
    while games_completed < num_games:
        # In a generic PettingZoo cycle, we step agents. But YukukabaParallelEnv handles parallel step.
        actions = {}
        for idx, agent in enumerate(test_env.agents):
            player_idx = int(agent.split("_")[1])
            # Ask the Rust backend for the heuristic action
            action_uid = test_env.unwrapped._env.get_heuristic_action(player_idx)
            actions[agent] = action_uid
            
            # Record observation and action for this step
            obs = test_env.unwrapped.observation_space(agent).sample() # Just to construct dict, wait.
            # We already have obs from reset() or step()
            pass
            
        # Get obs properly directly from the rust wrapper inside the loop instead
        raw_obs_list = test_env.unwrapped._env.get_observations()
        
        for idx, agent in enumerate(test_env.agents):
            player_idx = int(agent.split("_")[1])
            action_uid = actions[agent]
            current_game_obs[player_idx].append(raw_obs_list[player_idx])
            current_game_actions[player_idx].append(action_uid)
            
        _, rewards, terminations, _, _ = test_env.step(actions)
        
        # Check if game ended
        if all(terminations.values()) if terminations else True: # True if dict empty (game ended in previous step but we are in outer loop)
            # Actually YukuKabaParallelEnv handles returning done correctly
            pass
            
        # Refactored simple loop for parallel env
        pass
        
    pass

# Simplified loop:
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
