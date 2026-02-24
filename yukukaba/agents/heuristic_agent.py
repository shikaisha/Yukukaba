"""
yukukaba/agents/heuristic_agent.py
heuristic_agent.py から移動。インポートパスを yukukaba パッケージに統一。
"""
import random

from yukukaba.game.models import Card, Area, Player
from yukukaba.game.engine import Agent
from yukukaba.game.scoring import type_match, get_effective_friendly, can_place_animal


# ──────────────────────────────────────────────
# ドラフト評価関数
# ──────────────────────────────────────────────

def count_area_types(player: Player) -> set[str]:
    """パーク内の全エリアが持つ属性の集合"""
    types = set()
    for area in player.park.areas:
        types.update(area.effective_type)
    return types


def total_remaining_space(player: Player) -> int:
    """パーク内の全エリアの空きスペース合計"""
    total = 0
    for area in player.park.areas:
        used = sum(a.base_size for a in area.placed_animals)
        total += area.effective_size - used
    return total


def total_animal_size(player: Player) -> int:
    """animal_pool 内の全動物の必要スペース合計"""
    return sum(a.base_size for a in player.animal_pool)


def score_animal_card(animal: Card, player: Player) -> float:
    """動物カードのドラフト優先度スコア（高いほど良い）"""
    score = 0.0
    score += animal.base_point

    placeable_areas = [a for a in player.park.areas if type_match(animal, a)]
    if not placeable_areas:
        score -= 3.0
    else:
        score += 1.0

    score -= animal.base_size * 0.3
    same_name_count = sum(1 for a in player.animal_pool if a.name == animal.name)

    if animal.ability == "RED_PANDA_POINT_BOOST":
        score += same_name_count * 1.5
    elif animal.ability == "PENGUIN_POINT_BOOST":
        score += same_name_count * 1.0
    elif animal.ability == "LION_SIZE_REDUCTION":
        score += same_name_count * 1.0
    elif animal.ability == "BEAR_SOLO_BOOST":
        if same_name_count == 0:
            score += 1.0
    elif animal.ability == "SLOTH_SOLO_PENALTY":
        score += 0.5

    if not animal.base_friendly:
        score -= 0.5

    return score


def score_area_card(area_card: Card, player: Player) -> float:
    """エリアカードのドラフト優先度スコア"""
    score = 0.0
    score += area_card.area_odds * 2.0
    score += area_card.area_size * 0.3

    park_types = count_area_types(player)
    new_types = set(area_card.area_type) - park_types
    score += len(new_types) * 2.0

    space = total_remaining_space(player)
    animal_demand = total_animal_size(player)
    if animal_demand > space:
        score += 3.0

    return score


def score_expansion_card(exp_card: Card, player: Player) -> float:
    """拡張カードのドラフト優先度スコア"""
    score = 0.0

    if exp_card.effect == "ADD_TYPE":
        park_types = count_area_types(player)
        if exp_card.effect_value not in park_types:
            animals_needing = sum(
                1 for a in player.animal_pool
                if exp_card.effect_value in a.required_type
                and not type_match(a, _any_area_with_type(player, a))
            )
            score += 2.0 + animals_needing * 0.5
        else:
            score += 0.5
    elif exp_card.effect == "ADD_SIZE":
        space = total_remaining_space(player)
        animal_demand = total_animal_size(player)
        score += 3.0 if animal_demand > space else 1.0
    elif exp_card.effect == "ALL_FRIENDLY":
        hungry_count = sum(1 for a in player.animal_pool if not a.base_friendly)
        score += 1.0 + hungry_count * 0.5
    elif exp_card.effect == "PENALTY_SHIELD":
        score += 1.5

    return score


def _any_area_with_type(player: Player, animal: Card) -> bool:
    for area in player.park.areas:
        if type_match(animal, area):
            return True
    return False


def score_card(card: Card, player: Player, round_num: int, pick_num: int) -> float:
    if card.card_type == "animal":
        return score_animal_card(card, player)
    elif card.card_type == "area":
        return score_area_card(card, player)
    elif card.card_type == "expansion":
        return score_expansion_card(card, player)
    return 0.0


# ──────────────────────────────────────────────
# 拡張カードの配置先選択
# ──────────────────────────────────────────────

def choose_best_expansion_target(exp_card: Card, player: Player) -> Area:
    best_area = None
    best_score = -999

    for area in player.park.areas:
        score = 0.0

        if exp_card.effect == "ADD_TYPE":
            if exp_card.effect_value not in area.effective_type:
                gain = sum(
                    1 for a in player.animal_pool
                    if exp_card.effect_value in a.required_type
                    and not set(a.required_type) & set(area.effective_type)
                )
                score += 3.0 + gain
            else:
                score -= 1.0
        elif exp_card.effect == "ADD_SIZE":
            used = sum(a.base_size for a in area.placed_animals)
            remaining = area.effective_size - used
            score += (10 - remaining)
            score += area.area_odds
        elif exp_card.effect == "ALL_FRIENDLY":
            hungry_placeable = sum(
                1 for a in player.animal_pool
                if not a.base_friendly and type_match(a, area)
            )
            score += hungry_placeable * 2.0
            score += area.effective_size * 0.2
        elif exp_card.effect == "PENALTY_SHIELD":
            score += area.effective_size * 0.5
            score -= area.area_odds * 0.5

        if score > best_score:
            best_score = score
            best_area = area

    return best_area if best_area else player.park.areas[0]


# ──────────────────────────────────────────────
# Agent
# ──────────────────────────────────────────────

class HeuristicAgent(Agent):
    """ドラフトはヒューリスティック、配置はILPソルバー"""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()

    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        scored = [(score_card(c, player, round_num, pick_num), self.rng.random() * 0.01, c) for c in hand]
        scored.sort(reverse=True, key=lambda t: (t[0], t[1]))
        return scored[0][2]

    def choose_expansion_targets(
        self, expansions: list[Card], player: Player, round_num: int
    ) -> list[tuple[Card, Area]]:
        return [(exp, choose_best_expansion_target(exp, player)) for exp in expansions]

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        from yukukaba.game.solver import solve_placement
        return solve_placement(player)
