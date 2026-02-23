"""
ゆくカバくるカバ — テストケース
"""
import unittest
from cards import ALL_CARD_DEFS
from models import Card, Area, Park, Player
from scoring import (
    get_effective_friendly,
    get_effective_size,
    get_effective_point,
    can_place_animal,
    calculate_area_score,
    calculate_score,
    PENALTY_PER_OPEN_AREA,
    PENALTY_PER_UNPLACED_ANIMAL,
)
from engine import build_deck, Game, RandomAgent, NUM_PLAYERS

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
        """frog(grass,water) on savanna(grass) → True"""
        frog = make_card("frog")
        area = make_area("savanna")
        from scoring import type_match
        self.assertTrue(type_match(frog, area))

    def test_penguin_on_savanna(self):
        """penguin(water) on savanna(grass) → False"""
        penguin = make_card("penguin")
        area = make_area("savanna")
        from scoring import type_match
        self.assertFalse(type_match(penguin, area))

    def test_elephant_on_plateau(self):
        """elephant(grass,forest) on plateau(grass,forest) → True"""
        elephant = make_card("elephant")
        area = make_area("plateau")
        from scoring import type_match
        self.assertTrue(type_match(elephant, area))


class TestFriendly(unittest.TestCase):
    def test_hippo_on_wetland(self):
        """wetland(grass,water) → hippo becomes friendly"""
        hippo = make_card("hippo")
        area = make_area("wetland")
        self.assertTrue(get_effective_friendly(hippo, area))

    def test_hippo_on_savanna(self):
        """savanna(grass only) → hippo stays hungry"""
        hippo = make_card("hippo")
        area = make_area("savanna")
        self.assertFalse(get_effective_friendly(hippo, area))

    def test_food_makes_all_friendly(self):
        """food 拡張でハングリー動物もフレンドリーに"""
        lion = make_card("lion")
        area = make_area("savanna")
        area.attach_expansion(make_card("food"))
        self.assertTrue(get_effective_friendly(lion, area))


class TestCanPlace(unittest.TestCase):
    def test_basic_placement(self):
        """frog on camp (size=6, all types) → OK"""
        frog = make_card("frog")
        area = make_area("camp")
        self.assertTrue(can_place_animal(frog, area))

    def test_size_overflow(self):
        """elephant(size=6) on camp(size=6) → OK. 2nd elephant → NG"""
        area = make_area("camp")
        e1 = make_card("elephant", uid=1)
        e2 = make_card("elephant", uid=2)
        self.assertTrue(can_place_animal(e1, area))
        area.placed_animals.append(e1)
        self.assertFalse(can_place_animal(e2, area))

    def test_hungry_same_name_ok(self):
        """crocodile × 2 in lake(water, size=6) → OK (3+3=6 fits)"""
        area = make_area("lake")  # water, size=6
        c1 = make_card("crocodile", uid=1)
        c2 = make_card("crocodile", uid=2)
        area.placed_animals.append(c1)
        self.assertTrue(can_place_animal(c2, area))

    def test_hungry_different_name_ng(self):
        """crocodile + eel in same area → NG (different name hungry)"""
        area = make_area("lake")
        croc = make_card("crocodile", uid=1)
        eel = make_card("eel", uid=2)
        area.placed_animals.append(croc)
        self.assertFalse(can_place_animal(eel, area))

    def test_friendly_with_hungry_ng(self):
        """manatee(friendly) into area with eel(hungry) → NG"""
        area = make_area("lake")
        eel = make_card("eel", uid=1)
        manatee = make_card("manatee", uid=2)
        area.placed_animals.append(eel)
        self.assertFalse(can_place_animal(manatee, area))

    def test_lion_size_reduction(self):
        """lion × 2 → size 2 each. savanna(10) can fit 5 lions."""
        area = make_area("savanna")
        lions = [make_card("lion", uid=i) for i in range(5)]
        for lion in lions:
            self.assertTrue(can_place_animal(lion, area))
            area.placed_animals.append(lion)
        lion6 = make_card("lion", uid=99)
        self.assertFalse(can_place_animal(lion6, area))

    def test_lion_single_size_3(self):
        """lion × 1 → size 3"""
        area = make_area("savanna")
        lion = make_card("lion")
        self.assertEqual(get_effective_size(lion, area, hypothetical_extra_count=1), 3)


class TestEffectivePoint(unittest.TestCase):
    def test_red_panda_below_threshold(self):
        """red_panda × 1 → point = 1"""
        area = make_area("jungle")
        rp1 = make_card("red_panda", uid=1)
        area.placed_animals = [rp1]
        self.assertEqual(get_effective_point(rp1, area), 1)

    def test_red_panda_at_threshold(self):
        """red_panda × 2 → point = 3 each"""
        area = make_area("jungle")
        rps = [make_card("red_panda", uid=i) for i in range(2)]
        area.placed_animals = rps
        for rp in rps:
            self.assertEqual(get_effective_point(rp, area), 3)

    def test_penguin_below_threshold(self):
        """penguin × 2 → point = 1"""
        area = make_area("lake")
        pgs = [make_card("penguin", uid=i) for i in range(2)]
        area.placed_animals = pgs
        self.assertEqual(get_effective_point(pgs[0], area), 1)

    def test_penguin_at_threshold(self):
        """penguin × 3 → point = 2 each"""
        area = make_area("lake")
        pgs = [make_card("penguin", uid=i) for i in range(3)]
        area.placed_animals = pgs
        for pg in pgs:
            self.assertEqual(get_effective_point(pg, area), 2)

    def test_frog_boosted(self):
        """frog on area with water+forest → point = 2"""
        area = make_area("valley")
        frog = make_card("frog")
        area.placed_animals = [frog]
        self.assertEqual(get_effective_point(frog, area), 2)

    def test_frog_not_boosted(self):
        """frog on savanna(grass only) → point = 1"""
        area = make_area("savanna")
        frog = make_card("frog")
        area.placed_animals = [frog]
        self.assertEqual(get_effective_point(frog, area), 1)

    def test_bear_solo(self):
        """bear alone → point = 4"""
        area = make_area("jungle")
        bear = make_card("bear")
        area.placed_animals = [bear]
        self.assertEqual(get_effective_point(bear, area), 4)

    def test_bear_not_solo(self):
        """bear + bear → point = 3 (2 animals in area)"""
        area = make_area("jungle")
        area.attach_expansion(make_card("food"))
        b1 = make_card("bear", uid=1)
        b2 = make_card("bear", uid=2)
        area.placed_animals = [b1, b2]
        self.assertEqual(get_effective_point(b1, area), 3)

    def test_sloth_solo_zero(self):
        """sloth alone → point = 0"""
        area = make_area("jungle")
        sloth = make_card("sloth")
        area.placed_animals = [sloth]
        self.assertEqual(get_effective_point(sloth, area), 0)

    def test_sloth_with_friend(self):
        """sloth + red_panda → sloth point = 2"""
        area = make_area("jungle")
        sloth = make_card("sloth", uid=1)
        rp = make_card("red_panda", uid=2)
        area.placed_animals = [sloth, rp]
        self.assertEqual(get_effective_point(sloth, area), 2)


class TestScoring(unittest.TestCase):
    def test_empty_area_penalty(self):
        """空のcamp → 得点0 + ペナルティ-2"""
        area = make_area("camp")
        self.assertEqual(calculate_area_score(area), -2)

    def test_observation_shields_penalty(self):
        """observation付きの空エリア → ペナルティなし"""
        area = make_area("camp")
        area.attach_expansion(make_card("observation"))
        self.assertEqual(calculate_area_score(area), 0)

    def test_full_area_no_penalty(self):
        """camp(6) with elephant(6) → 5×1 = 5, no penalty"""
        area = make_area("camp")
        elephant = make_card("elephant")
        area.placed_animals = [elephant]
        self.assertEqual(calculate_area_score(area), 5)

    def test_x2_multiplier(self):
        """oasis(×2, size=1) with frog(size=1) → frog gets water+forest boost → 2×2 = 4"""
        area = make_area("oasis")
        frog = make_card("frog")
        area.placed_animals = [frog]
        self.assertEqual(get_effective_point(frog, area), 2)
        self.assertEqual(calculate_area_score(area), 4)

    def test_unplaced_penalty(self):
        """未配置動物3枚 → -6"""
        park = Park()
        park.add_area(make_area("camp"))
        unplaced = [make_card("elephant", uid=i) for i in range(3)]
        score = calculate_score(park, unplaced)
        self.assertEqual(score, -8)  # camp empty(-2) + 3 unplaced(-6)

    def test_red_panda_combo_scoring(self):
        """jungle(8, forest, ×1) + red_panda×2 (size2×2=4) → 3×2×1 = 6, remaining 4 → -2"""
        area = make_area("jungle")
        rps = [make_card("red_panda", uid=i) for i in range(2)]
        area.placed_animals = rps
        self.assertEqual(calculate_area_score(area), 4)  # 6 - 2

    def test_lion_combo_scoring(self):
        """savanna(10, grass, ×1) + lion×5 (size2×5=10) → 3×5×1 = 15"""
        area = make_area("savanna")
        lions = [make_card("lion", uid=i) for i in range(5)]
        area.placed_animals = lions
        self.assertEqual(calculate_area_score(area), 15)


class TestFullGame(unittest.TestCase):
    def test_random_game_runs(self):
        """ランダムエージェント3人で1ゲーム完走する"""
        agents = [RandomAgent(rng=__import__("random").Random(i)) for i in range(3)]
        game = Game(agents=agents, seed=42)
        results = game.run()
        self.assertEqual(len(results), NUM_PLAYERS)
        for p in results:
            self.assertIsInstance(p.total_score, int)
        print(f"\n=== Random Game Result ===")
        for p in results:
            print(f"  {p}")

    def test_deterministic_with_same_seed(self):
        """同じシードなら同じ結果"""
        def run_once(seed):
            agents = [RandomAgent(rng=__import__("random").Random(seed + i)) for i in range(3)]
            game = Game(agents=agents, seed=seed)
            return [(p.player_id, p.total_score) for p in game.run()]

        r1 = run_once(123)
        r2 = run_once(123)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
