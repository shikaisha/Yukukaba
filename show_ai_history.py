import time
import json
import numpy as np
import onnxruntime as ort
import statistics

from env import env
from models import Card, Area, Park, Player
from scoring import get_effective_size, calculate_area_score, PENALTY_PER_UNPLACED_ANIMAL, PENALTY_PER_OPEN_AREA

def dict_to_card(c_dict):
    if not c_dict: return None
    card = Card(
        name=c_dict["name"],
        card_type=c_dict.get("card_type", ""),
        area_type=c_dict.get("area_type", []),
        area_size=c_dict.get("area_size", 0),
        area_odds=c_dict.get("area_odds", 1),
        effect=c_dict.get("effect"),
        required_type=c_dict.get("required_type", []),
        base_friendly=c_dict.get("base_friendly", False),
        base_point=c_dict.get("base_point", 0),
        base_size=c_dict.get("base_size", 0),
        ability=c_dict.get("ability"),
        uid=c_dict.get("uid", 0)
    )
    return card

def dict_to_area(a_dict):
    card = dict_to_card(a_dict["card"])
    area = Area(card)
    area.effective_type = a_dict.get("effective_type", [])
    area.effective_size = a_dict.get("effective_size", card.area_size)
    area.has_food = a_dict.get("has_food", False)
    area.has_observation = a_dict.get("has_observation", False)
    area.expansions = [dict_to_card(c) for c in a_dict.get("expansions", [])]
    area.placed_animals = [dict_to_card(c) for c in a_dict.get("placed_animals", [])]
    return area

def print_ai_history(num_games=1, seed=42):
    model_path = "ppo_actor.onnx"
    try:
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
    except Exception as e:
        print(f"Failed to load ONNX model: {e}")
        return

    test_env = env()
    
    for game_idx in range(num_games):
        obs, info = test_env.reset(seed=seed + game_idx)
        print(f"\n=================== GAME {game_idx + 1} ===================")
        
        round_histories = []
        current_round_history = []
        current_round = 1
        
        while test_env.agents:
            state_json = test_env.unwrapped._env.get_state_json()
            state = json.loads(state_json)
            
            # Check if round changed or game ended to print park results
            if state["current_round"] > current_round:
                round_histories.append((current_round, current_round_history, state["players"][0]))
                current_round = state["current_round"]
                current_round_history = []
            
            p0_hand = state["hands"][0]
            p0_hand_cards = [dict_to_card(c) for c in p0_hand]
            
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
                    
                    chosen_card = next((c for c in p0_hand_cards if c.uid == action), None)
                    current_round_history.append((p0_hand_cards, chosen_card))
                else:
                    # Heuristic Agent
                    action = test_env.unwrapped._env.get_heuristic_action(player_idx)
                    actions[agent] = action
                    
            obs, rewards, terminations, truncations, infos = test_env.step(actions)
            
        # Game ended
        state_json = test_env.unwrapped._env.get_state_json()
        state = json.loads(state_json)
        round_histories.append((current_round, current_round_history, state["players"][0]))

        # --- Display History ---
        for rnd, history, p0_state in round_histories:
            print(f"\n--- Round {rnd} ---")
            print("【手札からの選択履歴】")
            for i, (hand, chosen) in enumerate(history):
                hand_names = [c.name for c in hand]
                chosen_name = chosen.name if chosen else "Unknown"
                print(f"  Pickup {i+1}: 手札 {hand_names}")
                print(f"            -> 選択: **{chosen_name}**")
            
            print("\n【ラウンド終了時のパーク配置】")
            areas = [dict_to_area(a) for a in p0_state["park"]["areas"]]
            unplaced = [dict_to_card(c) for c in p0_state["unplaced_animals"]]
            
            for area in areas:
                used = sum(get_effective_size(a, area) for a in area.placed_animals)
                rem = area.effective_size - used
                
                exp_names = [c.name for c in area.expansions]
                anim_names = [c.name for c in area.placed_animals]
                
                area_pts = calculate_area_score(area)
                penalty = PENALTY_PER_OPEN_AREA if (rem > 0 and not area.has_observation) else 0
                gained = area_pts - penalty
                
                print(f"  {exp_names} [{area.card.name}] {anim_names}  | 空き: {rem}マス, 獲得: {gained}点, ペナルティ: {penalty}点")
                
            unplaced_names = [c.name for c in unplaced]
            unplaced_pen = len(unplaced) * PENALTY_PER_UNPLACED_ANIMAL
            print(f"  余ったカード: {unplaced_names} | 余りペナルティ: {unplaced_pen}点")
            
        final_scores = state["players"]
        print("\n【最終結果】")
        for p in final_scores:
            print(f"  Player {p['player_id']}: {p['total_score']}点")
            
if __name__ == '__main__':
    print_ai_history()
