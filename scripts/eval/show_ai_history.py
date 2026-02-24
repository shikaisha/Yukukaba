"""
scripts/eval/show_ai_history.py — AI の 1 ゲームの意思決定履歴を表示
"""
import argparse
import json

import numpy as np
import onnxruntime as ort

from yukukaba.env import env
from yukukaba.game.models import Card, Area
from yukukaba.game.scoring import get_effective_size, calculate_area_score, PENALTY_PER_UNPLACED_ANIMAL, PENALTY_PER_OPEN_AREA


def dict_to_card(c_dict) -> Card | None:
    if not c_dict:
        return None
    return Card(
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
        uid=c_dict.get("uid", 0),
    )


def dict_to_area(a_dict) -> Area:
    card = dict_to_card(a_dict["card"])
    area = Area(card)
    area.effective_type = a_dict.get("effective_type", [])
    area.effective_size = a_dict.get("effective_size", card.area_size)
    area.has_food = a_dict.get("has_food", False)
    area.has_observation = a_dict.get("has_observation", False)
    area.expansions = [dict_to_card(c) for c in a_dict.get("expansions", [])]
    area.placed_animals = [dict_to_card(c) for c in a_dict.get("placed_animals", [])]
    return area


def print_ai_history(num_games: int = 1, seed: int = 42, model_path: str = "ppo_actor.onnx"):
    try:
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
    except Exception as e:
        print(f"Failed to load ONNX model: {e}")
        return

    test_env = env()
    for game_idx in range(num_games):
        obs, _ = test_env.reset(seed=seed + game_idx)
        print(f"\n{'='*60}\nGAME {game_idx + 1}\n{'='*60}")

        round_histories, current_round_history, current_round = [], [], 1

        while test_env.agents:
            state = json.loads(test_env.unwrapped._env.get_state_json())
            if state["current_round"] > current_round:
                round_histories.append((current_round, current_round_history, state["players"][0]))
                current_round = state["current_round"]
                current_round_history = []

            p0_hand = [dict_to_card(c) for c in state["hands"][0]]
            actions = {}
            for agent in test_env.agents:
                player_idx = int(agent.split("_")[1])
                if player_idx == 0:
                    obs_vec = obs[agent]["observation"].astype(np.float32)
                    mask = obs[agent]["action_mask"]
                    logits = session.run(None, {input_name: obs_vec[np.newaxis, :]})[0][0]
                    action = int(np.argmax(np.where(mask == 1, logits, -1e9)))
                    actions[agent] = action
                    chosen = next((c for c in p0_hand if c.uid == action), None)
                    current_round_history.append((p0_hand, chosen))
                else:
                    actions[agent] = test_env.unwrapped._env.get_heuristic_action(player_idx)
            obs, _, _, _, _ = test_env.step(actions)

        state = json.loads(test_env.unwrapped._env.get_state_json())
        round_histories.append((current_round, current_round_history, state["players"][0]))

        for rnd, history, p0_state in round_histories:
            print(f"\n--- Round {rnd} ---")
            for i, (hand, chosen) in enumerate(history):
                print(f"  Pickup {i+1}: 手札 {[c.name for c in hand]}")
                print(f"            -> 選択: **{chosen.name if chosen else 'Unknown'}**")
            print("\n【パーク配置】")
            for area in [dict_to_area(a) for a in p0_state["park"]["areas"]]:
                used = sum(get_effective_size(a, area) for a in area.placed_animals)
                rem = area.effective_size - used
                area_pts = calculate_area_score(area)
                penalty = PENALTY_PER_OPEN_AREA if rem > 0 and not area.has_observation else 0
                print(
                    f"  [{area.card.name}] exps={[c.name for c in area.expansions]}"
                    f" animals={[c.name for c in area.placed_animals]}"
                    f" | 空き={rem} 獲得={area_pts-penalty}pt"
                )
            unplaced = [dict_to_card(c) for c in p0_state["unplaced_animals"]]
            print(f"  余り: {[c.name for c in unplaced]} | ペナルティ: {len(unplaced)*PENALTY_PER_UNPLACED_ANIMAL}pt")

        print("\n【最終スコア】")
        for p in state["players"]:
            print(f"  Player {p['player_id']}: {p['total_score']}点")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="ppo_actor.onnx")
    args = parser.parse_args()
    print_ai_history(args.num_games, args.seed, args.model)


if __name__ == "__main__":
    main()
