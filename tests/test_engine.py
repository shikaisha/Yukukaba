"""
tests/test_engine.py — エンジンテスト（test_engine.py から移動）

インポートパスを yukukaba パッケージに統一。
"""
import unittest
import importlib

# オプショナル依存関係のチェック
_has_pulp = importlib.util.find_spec("pulp") is not None
_has_rust = importlib.util.find_spec("yukukaba_core") is not None
_engine_ok = _has_pulp  # solver が pulp に依存

from yukukaba.game.cards import ALL_CARD_DEFS
from yukukaba.game.models import Card, Area, Park, Player
from yukukaba.game.scoring import (
    type_match,
    get_effective_friendly,
    get_effective_size,
    get_effective_point,
    can_place_animal,
    calculate_area_score,
    calculate_score,
    PENALTY_PER_OPEN_AREA,
    PENALTY_PER_UNPLACED_ANIMAL,
)
from yukukaba.game.engine import build_deck, Game, RandomAgent, NUM_PLAYERS


# ────────────────────────
# Helper
# ────────────────────────
def make_card(name: str, uid: int = 0) -> Card:
    card_def = next(d for d in ALL_CARD_DEFS if d["name"] == name)
    return Card.from_def(card_def, uid)

def make_area(name: str, uid: int = 0) -> Area:
    return Area(card=make_card(name, uid))


class TestDeckConstruction(unittest.TestCase):
    def test_deck_size(self):
        deck = build_deck()
        self.assertEqual(len(deck), 90)

    def test_no_camp_in_deck(self):
        deck = build_deck()
        self.assertTrue(all(c.name != "camp" for c in deck))


class TestTypeMatch(unittest.TestCase):
    def test_frog_on_savanna(self):
        self.assertTrue(type_match(make_card("frog"), make_area("savanna")))

    def test_penguin_on_savanna(self):
        self.assertFalse(type_match(make_card("penguin"), make_area("savanna")))

    def test_elephant_on_plateau(self):
        self.assertTrue(type_match(make_card("elephant"), make_area("plateau")))


class TestFriendly(unittest.TestCase):
    def test_hippo_on_wetland(self):
        self.assertTrue(get_effective_friendly(make_card("hippo"), make_area("wetland")))

    def test_hippo_on_savanna(self):
        self.assertFalse(get_effective_friendly(make_card("hippo"), make_area("savanna")))

    def test_food_makes_all_friendly(self):
        area = make_area("savanna")
        area.attach_expansion(make_card("food"))
        self.assertTrue(get_effective_friendly(make_card("lion"), area))


class TestCanPlace(unittest.TestCase):
    def test_basic_placement(self):
        self.assertTrue(can_place_animal(make_card("frog"), make_area("camp")))

    def test_size_overflow(self):
        area = make_area("camp")
        e1 = make_card("elephant", uid=1)
        e2 = make_card("elephant", uid=2)
        self.assertTrue(can_place_animal(e1, area))
        area.placed_animals.append(e1)
        self.assertFalse(can_place_animal(e2, area))

    def test_hungry_same_name_ok(self):
        area = make_area("lake")
        c1 = make_card("crocodile", uid=1)
        c2 = make_card("crocodile", uid=2)
        area.placed_animals.append(c1)
        self.assertTrue(can_place_animal(c2, area))

    def test_hungry_different_name_ng(self):
        area = make_area("lake")
        area.placed_animals.append(make_card("crocodile", uid=1))
        self.assertFalse(can_place_animal(make_card("eel", uid=2), area))

    def test_friendly_with_hungry_ng(self):
        area = make_area("lake")
        area.placed_animals.append(make_card("eel", uid=1))
        self.assertFalse(can_place_animal(make_card("manatee", uid=2), area))

    def test_lion_size_reduction(self):
        area = make_area("savanna")
        lions = [make_card("lion", uid=i) for i in range(5)]
        for lion in lions:
            self.assertTrue(can_place_animal(lion, area))
            area.placed_animals.append(lion)
        self.assertFalse(can_place_animal(make_card("lion", uid=99), area))

    def test_lion_single_size_3(self):
        area = make_area("savanna")
        lion = make_card("lion")
        self.assertEqual(get_effective_size(lion, area, hypothetical_extra_count=1), 3)


class TestEffectivePoint(unittest.TestCase):
    def test_red_panda_below_threshold(self):
        area = make_area("jungle")
        rp = make_card("red_panda", uid=1)
        area.placed_animals = [rp]
        self.assertEqual(get_effective_point(rp, area), 1)

    def test_red_panda_at_threshold(self):
        area = make_area("jungle")
        rps = [make_card("red_panda", uid=i) for i in range(2)]
        area.placed_animals = rps
        for rp in rps:
            self.assertEqual(get_effective_point(rp, area), 3)

    def test_frog_boosted(self):
        area = make_area("valley")
        frog = make_card("frog")
        area.placed_animals = [frog]
        self.assertEqual(get_effective_point(frog, area), 2)

    def test_bear_solo(self):
        area = make_area("jungle")
        bear = make_card("bear")
        area.placed_animals = [bear]
        self.assertEqual(get_effective_point(bear, area), 4)

    def test_sloth_solo_zero(self):
        area = make_area("jungle")
        sloth = make_card("sloth")
        area.placed_animals = [sloth]
        self.assertEqual(get_effective_point(sloth, area), 0)

    def test_sloth_with_friend(self):
        area = make_area("jungle")
        sloth = make_card("sloth", uid=1)
        rp = make_card("red_panda", uid=2)
        area.placed_animals = [sloth, rp]
        self.assertEqual(get_effective_point(sloth, area), 2)


class TestScoring(unittest.TestCase):
    def test_empty_area_penalty(self):
        self.assertEqual(calculate_area_score(make_area("camp")), -2)

    def test_observation_shields_penalty(self):
        area = make_area("camp")
        area.attach_expansion(make_card("observation"))
        self.assertEqual(calculate_area_score(area), 0)

    def test_full_area_no_penalty(self):
        area = make_area("camp")
        area.placed_animals = [make_card("elephant")]
        self.assertEqual(calculate_area_score(area), 5)

    def test_x2_multiplier(self):
        area = make_area("oasis")
        frog = make_card("frog")
        area.placed_animals = [frog]
        self.assertEqual(get_effective_point(frog, area), 2)
        self.assertEqual(calculate_area_score(area), 4)

    def test_unplaced_penalty(self):
        park = Park()
        park.add_area(make_area("camp"))
        unplaced = [make_card("elephant", uid=i) for i in range(3)]
        self.assertEqual(calculate_score(park, unplaced), -8)

    def test_lion_combo_scoring(self):
        area = make_area("savanna")
        area.placed_animals = [make_card("lion", uid=i) for i in range(5)]
        self.assertEqual(calculate_area_score(area), 15)


class TestFullGame(unittest.TestCase):
    def test_random_game_runs(self):
        import random
        agents = [RandomAgent(rng=random.Random(i)) for i in range(3)]
        results = Game(agents=agents, seed=42).run()
        self.assertEqual(len(results), NUM_PLAYERS)
        for p in results:
            self.assertIsInstance(p.total_score, int)

    def test_deterministic_with_same_seed(self):
        import random
        def run_once(seed):
            agents = [RandomAgent(rng=random.Random(seed + i)) for i in range(3)]
            return [(p.player_id, p.total_score) for p in Game(agents=agents, seed=seed).run()]
        self.assertEqual(run_once(123), run_once(123))


if __name__ == "__main__":
    unittest.main(verbosity=2)
