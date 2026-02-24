"""
ゆくカバくるカバ — ゲーム進行エンジン (3人・スタンダード)
"""
from __future__ import annotations
import random
from typing import Callable

from cards import ALL_CARD_DEFS
from models import Card, Area, Park, Player
from scoring import calculate_score

# ──────────────────────────────────────────────
# 定数
# ──────────────────────────────────────────────
NUM_PLAYERS = 3
NUM_ROUNDS = 3
HAND_SIZE = {1: 9, 2: 8, 3: 7}
DRAFT_DIRECTION = {1: 1, 2: -1, 3: 1}


# ──────────────────────────────────────────────
# デッキ構築
# ──────────────────────────────────────────────

def build_deck(rng: random.Random | None = None) -> list[Card]:
    if rng is None:
        rng = random.Random()
    deck = []
    uid = 0
    for card_def in ALL_CARD_DEFS:
        if card_def["name"] == "camp":
            continue
        for _ in range(card_def.get("copies_in_deck", 0)):
            deck.append(Card.from_def(card_def, uid))
            uid += 1
    rng.shuffle(deck)
    return deck


def make_camp_card(uid: int) -> Card:
    camp_def = [d for d in ALL_CARD_DEFS if d["name"] == "camp"][0]
    return Card.from_def(camp_def, uid)


# ──────────────────────────────────────────────
# ドラフト
# ──────────────────────────────────────────────

def deal_hands(deck: list[Card], hand_size: int) -> list[list[Card]]:
    total = hand_size * NUM_PLAYERS
    dealt = deck[:total]
    del deck[:total]
    hands = []
    for i in range(NUM_PLAYERS):
        hands.append(dealt[i * hand_size : (i + 1) * hand_size])
    return hands


def rotate_hands(hands: list[list[Card]], direction: int):
    if direction == 1:
        last = hands.pop()
        hands.insert(0, last)
    else:
        first = hands.pop(0)
        hands.append(first)


# ──────────────────────────────────────────────
# Agent interface
# ──────────────────────────────────────────────

class Agent:
    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        raise NotImplementedError

    def choose_expansion_targets(
        self, expansions: list[Card], player: Player, round_num: int
    ) -> list[tuple[Card, Area]]:
        raise NotImplementedError

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        raise NotImplementedError


class RandomAgent(Agent):
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()

    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        return self.rng.choice(hand)

    def choose_expansion_targets(
        self, expansions: list[Card], player: Player, round_num: int
    ) -> list[tuple[Card, Area]]:
        result = []
        for exp in expansions:
            target = self.rng.choice(player.park.areas)
            result.append((exp, target))
        return result

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        from scoring import can_place_animal
        animals = list(player.animal_pool)
        self.rng.shuffle(animals)
        unplaced = []
        for animal in animals:
            placed = False
            areas_shuffled = list(player.park.areas)
            self.rng.shuffle(areas_shuffled)
            for area in areas_shuffled:
                if can_place_animal(animal, area):
                    area.placed_animals.append(animal)
                    placed = True
                    break
            if not placed:
                unplaced.append(animal)
        return unplaced


# ──────────────────────────────────────────────
# Game
# ──────────────────────────────────────────────

class Game:
    def __init__(self, agents: list[Agent], seed: int | None = None):
        assert len(agents) == NUM_PLAYERS
        self.agents = agents
        self.rng = random.Random(seed)
        self.players: list[Player] = []
        self.deck: list[Card] = []

    def setup(self):
        self.deck = build_deck(self.rng)
        self.players = []
        camp_uid_start = 10000
        for i in range(NUM_PLAYERS):
            p = Player(player_id=i)
            camp = make_camp_card(camp_uid_start + i)
            p.park.add_area(Area(card=camp))
            self.players.append(p)

    def run(self) -> list[Player]:
        self.setup()
        for round_num in range(1, NUM_ROUNDS + 1):
            self._run_round(round_num)
        return sorted(self.players, key=lambda p: p.total_score, reverse=True)

    def _run_round(self, round_num: int):
        hand_size = HAND_SIZE[round_num]
        direction = DRAFT_DIRECTION[round_num]

        # ── PHASE 1: DRAFT ──
        hands = deal_hands(self.deck, hand_size)

        for pick in range(hand_size):
            choices = []
            for i, player in enumerate(self.players):
                chosen = self.agents[i].choose_draft_card(
                    hand=list(hands[i]),
                    player=player,
                    round_num=round_num,
                    pick_num=pick,
                )
                assert chosen in hands[i], f"Agent chose a card not in hand: {chosen}"
                choices.append(chosen)

            for i, player in enumerate(self.players):
                player.staged_cards.append(choices[i])
                hands[i].remove(choices[i])

            rotate_hands(hands, direction)

        # ── PHASE 2: PARK DEVELOPMENT ──
        for i, player in enumerate(self.players):
            # 2a. エリアカード
            area_cards = [c for c in player.staged_cards if c.card_type == "area"]
            for ac in area_cards:
                player.park.add_area(Area(card=ac))

            # 2b. 拡張カード
            exp_cards = [c for c in player.staged_cards if c.card_type == "expansion"]
            if exp_cards:
                targets = self.agents[i].choose_expansion_targets(exp_cards, player, round_num)
                for exp_card, target_area in targets:
                    assert target_area in player.park.areas
                    target_area.attach_expansion(exp_card)

            # 2c. 動物カード → animal_pool に追加
            animal_cards = [c for c in player.staged_cards if c.card_type == "animal"]
            player.animal_pool.extend(animal_cards)
            player.staged_cards = []

            # 全エリアの配置済み動物をクリア（再配置のため）
            for area in player.park.areas:
                area.placed_animals = []

            # 全動物を再配置 (animal_pool が唯一の動物ソース)
            unplaced = self.agents[i].place_animals(player, round_num)
            player.unplaced_animals = unplaced

            # ── 整合性チェック ──
            placed_count = sum(len(a.placed_animals) for a in player.park.areas)
            total = placed_count + len(player.unplaced_animals)
            assert total == len(player.animal_pool), (
                f"Animal count mismatch: placed={placed_count} + unplaced={len(player.unplaced_animals)} "
                f"= {total}, but pool={len(player.animal_pool)}"
            )

        # ── PHASE 3: SCORING ──
        for player in self.players:
            round_score = calculate_score(player.park, player.unplaced_animals)
            player.total_score += round_score

            # 動物回収: pool はそのまま維持。エリアと unplaced をクリアするだけ。
            # animal_pool は「このプレイヤーが持っている全動物」の正規リスト。
            # 次ラウンドでまた pool 全体を再配置する。
            for area in player.park.areas:
                area.placed_animals = []
            player.unplaced_animals = []


# ──────────────────────────────────────────────
# ILP Agent
# ──────────────────────────────────────────────

class SolverAgent(Agent):
    """ドラフトはランダム、配置はDFSソルバーに委譲。（旧名: ILPAgent）"""
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()

    def choose_draft_card(self, hand: list[Card], player: Player, round_num: int, pick_num: int) -> Card:
        return self.rng.choice(hand)

    def choose_expansion_targets(
        self, expansions: list[Card], player: Player, round_num: int
    ) -> list[tuple[Card, Area]]:
        result = []
        for exp in expansions:
            target = self.rng.choice(player.park.areas)
            result.append((exp, target))
        return result

    def place_animals(self, player: Player, round_num: int) -> list[Card]:
        from solver import solve_placement
        return solve_placement(player)
