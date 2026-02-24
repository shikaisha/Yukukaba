"""
scripts/eval/debug_worst.py — ワーストケース分析
"""
import argparse
import random

from yukukaba.game.engine import (
    Game, NUM_PLAYERS, NUM_ROUNDS, HAND_SIZE, DRAFT_DIRECTION,
    deal_hands, rotate_hands, build_deck, make_camp_card,
)
from yukukaba.game.models import Card, Area, Park, Player
from yukukaba.agents.heuristic_agent import HeuristicAgent
from yukukaba.game.scoring import (
    get_effective_point, get_effective_size,
    calculate_area_score, calculate_score,
)


def run_and_analyze(game_seed: int):
    agents = [HeuristicAgent(rng=random.Random(game_seed + i)) for i in range(3)]
    rng = random.Random(game_seed)
    deck = build_deck(rng)
    players = []
    for i in range(NUM_PLAYERS):
        p = Player(player_id=i)
        camp = make_camp_card(10000 + i)
        p.park.add_area(Area(card=camp))
        players.append(p)

    for round_num in range(1, NUM_ROUNDS + 1):
        hand_size  = HAND_SIZE[round_num]
        direction  = DRAFT_DIRECTION[round_num]
        hands = deal_hands(deck, hand_size)

        for pick in range(hand_size):
            choices = [
                agents[i].choose_draft_card(
                    hand=list(hands[i]), player=players[i],
                    round_num=round_num, pick_num=pick,
                )
                for i in range(NUM_PLAYERS)
            ]
            for i, player in enumerate(players):
                player.staged_cards.append(choices[i])
                hands[i].remove(choices[i])
            rotate_hands(hands, direction)

        for i, player in enumerate(players):
            for ac in [c for c in player.staged_cards if c.card_type == "area"]:
                player.park.add_area(Area(card=ac))
            exp_cards = [c for c in player.staged_cards if c.card_type == "expansion"]
            if exp_cards:
                for exp_card, target_area in agents[i].choose_expansion_targets(exp_cards, player, round_num):
                    target_area.attach_expansion(exp_card)
            player.animal_pool.extend(c for c in player.staged_cards if c.card_type == "animal")
            player.staged_cards = []
            for area in player.park.areas:
                area.placed_animals = []
            player.unplaced_animals = agents[i].place_animals(player, round_num)

        print(f"\n{'='*60}\n  ROUND {round_num}\n{'='*60}")
        for player in players:
            round_score = calculate_score(player.park, player.unplaced_animals)
            print(f"\n  Player {player.player_id} (round={round_score}, cumulative={player.total_score + round_score})")
            for area in player.park.areas:
                used = sum(get_effective_size(a, area) for a in area.placed_animals)
                area_score = calculate_area_score(area)
                animals_str = ", ".join(
                    f"{a.name}({get_effective_point(a, area)}pt, sz={get_effective_size(a, area)})"
                    for a in area.placed_animals
                ) or "(empty)"
                exp_str = ", ".join(e.name for e in area.expansions) or "none"
                print(
                    f"    {area.name:>10s} | type={area.effective_type} size={area.effective_size}"
                    f" used={used} remain={area.effective_size-used} odds=x{area.area_odds}"
                )
                print(f"{'':>15s} exp=[{exp_str}]")
                print(f"{'':>15s} animals=[{animals_str}] → {area_score}pt")
            if player.unplaced_animals:
                up = ", ".join(f"{a.name}(sz={a.base_size})" for a in player.unplaced_animals)
                print(f"    {'UNPLACED':>10s}: [{up}] → {len(player.unplaced_animals)*-2}pt")

        for player in players:
            player.total_score += calculate_score(player.park, player.unplaced_animals)
            # recall animals back to pool for next round
            for area in player.park.areas:
                player.animal_pool.extend(area.placed_animals)
                area.placed_animals = []
            player.animal_pool.extend(player.unplaced_animals)
            player.unplaced_animals = []

    print(f"\n{'='*60}\n  FINAL SCORES\n{'='*60}")
    for p in sorted(players, key=lambda p: p.total_score, reverse=True):
        print(f"  Player {p.player_id}: {p.total_score} pts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    results = []
    for game_idx in range(args.num_games):
        gs = rng.randint(0, 2**31)
        run_result = Game(
            agents=[HeuristicAgent(rng=random.Random(gs + i)) for i in range(3)],
            seed=gs,
        ).run()
        scores = {p.player_id: p.total_score for p in run_result}
        results.append((min(scores.values()), gs, scores))

    results.sort(key=lambda t: t[0])
    print("=== TOP WORST GAMES ===")
    for rank, (min_score, seed, scores) in enumerate(results[:5]):
        print(f"  #{rank+1}: seed={seed}, scores={scores}, worst={min_score}")

    worst_seed = results[0][1]
    print(f"\n\n{'#'*60}\n  DETAILED ANALYSIS (seed={worst_seed})\n{'#'*60}")
    run_and_analyze(worst_seed)


if __name__ == "__main__":
    main()
