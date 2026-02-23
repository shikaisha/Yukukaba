import time
import numpy as np
import onnxruntime as ort
from env import env
import statistics

def evaluate_agents(model_path="ppo_actor.onnx", num_games=1000, seed=42):
    print(f"Evaluating PPO ({model_path}) vs Heuristic (2 players)")
    print(f"Games: {num_games}")
    
    test_env = env()
    
    # Init ONNX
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
        obs, info = test_env.reset(seed=seed + game_idx)
        
        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                
                if player_idx == 0:
                    # PPO Agent
                    obs_vec = obs[agent]["observation"].astype(np.float32)
                    mask = obs[agent]["action_mask"]
                    
                    logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                    valid_logits = np.where(mask == 1, logits, -1e9)
                    action = int(np.argmax(valid_logits))
                    actions[agent] = action
                else:
                    # Heuristic Agent
                    action = test_env.unwrapped._env.get_heuristic_action(player_idx)
                    actions[agent] = action
                    
            obs, rewards, terminations, truncations, infos = test_env.step(actions)
            
        # Game over, record scores
        final_scores = test_env.unwrapped._env.get_scores()
        ppo_score = final_scores[0]
        h1_score = final_scores[1]
        h2_score = final_scores[2]
        
        scores["ppo"].append(ppo_score)
        scores["heuristic"].extend([h1_score, h2_score])
        
        max_score = max(final_scores)
        winners = [i for i, s in enumerate(final_scores) if s == max_score]
        
        if len(winners) > 1:
            wins["draw"] += 1
        elif 0 in winners:
            wins["ppo"] += 1
        else:
            wins["heuristic"] += 1
            
        if (game_idx + 1) % 100 == 0:
            print(f"Played {game_idx + 1}/{num_games} games...")
            
    elapsed = time.time() - start_time
    print(f"\n--- Evaluation Results ({num_games} games) ---")
    print(f"Time: {elapsed:.2f}s ({elapsed/num_games:.3f}s/game)")
    
    print("\nWin Rates:")
    print(f"  PPO (P0):       {wins['ppo']:>4d} wins ({wins['ppo']/num_games*100:5.1f}%)")
    print(f"  Heuristic (P1, P2): {wins['heuristic']:>4d} wins ({wins['heuristic']/num_games*100:5.1f}%)")
    print(f"  Draws:          {wins['draw']:>4d} throws ({wins['draw']/num_games*100:5.1f}%)")
    
    print("\nScore Stats:")
    print(f"  PPO       | Mean: {statistics.mean(scores['ppo']):5.1f} | Med: {statistics.median(scores['ppo']):5.1f} | Max: {max(scores['ppo']):>3d} | Min: {min(scores['ppo']):>3d}")
    print(f"  Heuristic | Mean: {statistics.mean(scores['heuristic']):5.1f} | Med: {statistics.median(scores['heuristic']):5.1f} | Max: {max(scores['heuristic']):>3d} | Min: {min(scores['heuristic']):>3d}")
    
if __name__ == '__main__':
    # You can change to 'bc_model.onnx' to test BC model
    evaluate_agents("ppo_actor.onnx", 1000)
    
    print("\n" + "="*50 + "\n")
    
    # Also test BC model for comparison
    evaluate_agents("bc_model.onnx", 100)
