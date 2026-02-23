import onnxruntime as ort
import numpy as np
from models import Card, Area, Player
from engine import Agent
from env import YukukabaParallelEnv

class ONNXAgent(Agent):
    def __init__(self, model_path: str = "bc_model.onnx"):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        # To compute observations without running the full env manually,
        # we realistically need the 378-dim observation vector.
        # This will be integrated correctly when we use the RLEnv for self-play.
        
    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        # In a real game loop controlled by Python, we would rely on env.step(),
        # not the raw Engine's loop unless we translate State to observation here.
        # Since we use env.py for stepping, we won't actually call this directly 
        # for draft if using the RL loop, but we keep this signature for generic Engine uses.
        raise NotImplementedError("ONNXAgent should be used within the Gymnasium/PettingZoo Env loop")

    def choose_expansion_targets(self, expansions: list[Card], player: Player, round_num: int) -> list[tuple[Card, Area]]:
        from heuristic_agent import choose_best_expansion_target
        result = []
        for exp in expansions:
            target = choose_best_expansion_target(exp, player)
            result.append((exp, target))
        return result

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        from solver import solve_placement
        return solve_placement(player)

def run_self_play_onnx(model_path="bc_model.onnx", num_games=10, seed=42):
    """
    Test script to run the ONNX model in the parallel environment.
    """
    from env import env
    import time
    
    test_env = env()
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    
    start = time.time()
    for game_idx in range(num_games):
        obs, info = test_env.reset(seed=seed + game_idx)
        
        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                # 1. 観測ベクトルの取得と前処理
                obs_vec = obs[agent]["observation"].astype(np.float32)
                mask = obs[agent]["action_mask"]
                
                # 2. モデル推論
                logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                
                # 3. マスキングとアクションの決定
                # Invalid actions receive a large penalty to prevent selection
                valid_logits = np.where(mask == 1, logits, -1e9)
                action = int(np.argmax(valid_logits))
                
                actions[agent] = action
                
            obs, rewards, terminations, truncations, infos = test_env.step(actions)
            
    elapsed = time.time() - start
    print(f"ONNX Self-Play: {num_games} games finished in {elapsed:.3f} s ({(elapsed)/num_games:.3f} s/game)")
    return elapsed

if __name__ == "__main__":
    import os
    if os.path.exists("bc_model.onnx"):
        run_self_play_onnx()
    else:
        print("Please train the model on Colab and download 'bc_model.onnx' to run this script.")
