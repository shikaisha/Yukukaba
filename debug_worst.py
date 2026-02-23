"""
ゆくカバくるカバ — ワーストケース分析
Heuristic×3 で最低スコアのゲームを詳細に再現する
"""
import random
import copy
from engine import (
    Game, NUM_PLAYERS, NUM_ROUNDS, HAND_SIZE, DRAFT_DIRECTION,
    deal_hands, rotate_hands, build_deck, make_camp_card,
)
from models import Card, Area, Park, Player
from heuristic_agent import HeuristicAgent
from scoring import (
    get_effective_point, get_effective_size,
    calculate_area_score, calculate_score,
)


def run_and_analyze(game_seed: int):
    """1ゲームを手動で進行し、各ラウンドの配置状態をスコア計算前に出力"""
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
        hand_size = HAND_SIZE[round_num]
        direction = DRAFT_DIRECTION[round_num]

        # PHASE 1: DRAFT
        hands = deal_hands(deck, hand_size)
        for pick in range(hand_size):
            choices = []
            for i, player in enumerate(players):
                chosen = agents[i].choose_draft_card(
                    hand=list(hands[i]), player=player,
                    round_num=round_num, pick_num=pick,
                )
                choices.append(chosen)
            for i, player in enumerate(players):
                player.staged_cards.append(choices[i])
                hands[i].remove(choices[i])
            rotate_hands(hands, direction)

        # PHASE 2: PARK DEVELOPMENT
        for i, player in enumerate(players):
            area_cards = [c for c in player.staged_cards if c.card_type == "area"]
            for ac in area_cards:
                player.park.add_area(Area(card=ac))

            exp_cards = [c for c in player.staged_cards if c.card_type == "expansion"]
            if exp_cards:
                targets = agents[i].choose_expansion_targets(exp_cards, player, round_num)
                for exp_card, target_area in targets:
                    target_area.attach_expansion(exp_card)

            animal_cards = [c for c in player.staged_cards if c.card_type == "animal"]
            player.animal_pool.extend(animal_cards)
            player.staged_cards = []

            for area in player.park.areas:
                area.placed_animals = []

            unplaced = agents[i].place_animals(player, round_num)
            player.unplaced_animals = unplaced

        # ── ここで配置状態を出力（recall 前）──
        print(f"\n{'='*60}")
        print(f"  ROUND {round_num}")
        print(f"{'='*60}")

        for player in players:
            round_score = calculate_score(player.park, player.unplaced_animals)

            print(f"\n  --- Player {player.player_id} "
                  f"(Round {round_num} score: {round_score}, "
                  f"cumulative: {player.total_score + round_score}) ---")

            for area in player.park.areas:
                used = sum(get_effective_size(a, area) for a in area.placed_animals)
                remaining = area.effective_size - used
                area_score = calculate_area_score(area)
                animals_str = ", ".join(
                    f"{a.name}({get_effective_point(a, area)}pt, sz={get_effective_size(a, area)})"
                    for a in area.placed_animals
                )
                if not animals_str:
                    animals_str = "(empty)"
                exp_str = ", ".join(e.name for e in area.expansions) or "none"

                print(f"    {area.name:>10s} | type={area.effective_type} "
                      f"| size={area.effective_size} used={used} remain={remaining} "
                      f"| odds=x{area.area_odds} "
                      f"| obs={'Y' if area.has_observation else 'N'} "
                      f"| food={'Y' if area.has_food else 'N'}")
                print(f"{'':>15s} exp=[{exp_str}]")
                print(f"{'':>15s} animals=[{animals_str}] → {area_score}pt")

            if player.unplaced_animals:
                unplaced_str = ", ".join(
                    f"{a.name}(sz={a.base_size})" for a in player.unplaced_animals
                )
                print(f"    {'UNPLACED':>10s}: [{unplaced_str}] → {len(player.unplaced_animals) * -2}pt")
            else:
                print(f"    {'UNPLACED':>10s}: none")

            # ドラフトで取ったカードの内訳
            pool_animals = len(player.animal_pool)
            print(f"    {'POOL SIZE':>10s}: {pool_animals} animals in pool")

        # PHASE 3: SCORING
        for player in players:
            round_score = calculate_score(player.park, player.unplaced_animals)
            player.total_score += round_score
            player.recall_animals()

    print(f"\n{'='*60}")
    print(f"  FINAL SCORES")
    print(f"{'='*60}")
    for p in sorted(players, key=lambda p: p.total_score, reverse=True):
        print(f"  Player {p.player_id}: {p.total_score} pts")


def main():
    rng = random.Random(42)

    # 全ゲームのスコアを集める
    results = []
    for game_idx in range(5):
        game_seed = rng.randint(0, 2**31)
        agents = [HeuristicAgent(rng=random.Random(game_seed + i)) for i in range(3)]
        game = Game(agents=agents, seed=game_seed)
        run_result = game.run()
        scores = {p.player_id: p.total_score for p in run_result}
        min_score = min(scores.values())
        results.append((min_score, game_seed, scores))

    results.sort(key=lambda t: t[0])

    print("=== TOP 5 WORST GAMES ===\n")
    for rank, (min_score, seed, scores) in enumerate(results[:5]):
        print(f"  #{rank+1}: seed={seed}, scores={scores}, worst={min_score}")

    # 最悪のゲームを詳細分析
    worst_seed = results[0][1]
    print(f"\n\n{'#'*60}")
    print(f"  DETAILED ANALYSIS OF WORST GAME (seed={worst_seed})")
    print(f"{'#'*60}")
    run_and_analyze(worst_seed)


if __name__ == "__main__":
    main()
