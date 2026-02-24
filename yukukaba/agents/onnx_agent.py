"""
yukukaba/agents/onnx_agent.py
onnx_agent.py から移動。インポートパスを yukukaba パッケージに統一。
"""
import onnxruntime as ort
import numpy as np

from yukukaba.game.models import Card, Area, Player
from yukukaba.game.engine import Agent


class ONNXAgent(Agent):
    def __init__(self, model_path: str = "bc_model.onnx"):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name

    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        raise NotImplementedError("ONNXAgent should be used within the PettingZoo Env loop")

    def choose_expansion_targets(self, expansions: list[Card], player: Player, round_num: int) -> list[tuple[Card, Area]]:
        from yukukaba.agents.heuristic_agent import choose_best_expansion_target
        return [(exp, choose_best_expansion_target(exp, player)) for exp in expansions]

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        from yukukaba.game.solver import solve_placement
        return solve_placement(player)


def run_self_play_onnx(model_path: str = "bc_model.onnx", num_games: int = 10, seed: int = 42):
    """ONNX モデルを並列環境で自己対戦させるテスト"""
    import time
    from yukukaba.env import env

    test_env = env()
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name

    start = time.time()
    for game_idx in range(num_games):
        obs, _ = test_env.reset(seed=seed + game_idx)
        while test_env.agents:
            actions = {}
            for agent in test_env.agents:
                obs_vec = obs[agent]["observation"].astype(np.float32)
                mask = obs[agent]["action_mask"]
                logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                valid_logits = np.where(mask == 1, logits, -1e9)
                actions[agent] = int(np.argmax(valid_logits))
            obs, *_ = test_env.step(actions)

    elapsed = time.time() - start
    print(f"ONNX Self-Play: {num_games} games in {elapsed:.3f}s ({elapsed/num_games:.3f}s/game)")
    return elapsed


if __name__ == "__main__":
    import os
    if os.path.exists("bc_model.onnx"):
        run_self_play_onnx()
    else:
        print("Please provide 'bc_model.onnx' to run this script.")
